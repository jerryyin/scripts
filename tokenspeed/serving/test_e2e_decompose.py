#!/usr/bin/env python3
"""CPU tests for e2e_decompose.py, on small synthetic inputs (run with pytest or directly)."""

from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from log_fixtures import (batch, evalscope_db, finish, finish_acc, hidden_decode_log,  # noqa: E402,F401
                          lockstep_engine_log, ts, write_agentic_c1)


def load(rel: str):
    spec = importlib.util.spec_from_file_location(Path(rel).stem, HERE / rel)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_e2e_decompose_residency_phases_and_markdown() -> None:
    e2e = load("e2e_decompose.py")
    T = 1_800_000_000.0
    lines = []
    for i in range(4):  # 4 prefill chunks of 1000 tokens, 0.1 s each
        lines.append(batch(T + 0.1 * i, "Prefill", 0, new_seq=1, new_token=1000, running_req=2, queue_req=3))
    for i in range(6):  # decode at full batch 2, one line per 0.2 s
        lines.append(batch(T + 0.4 + 0.2 * i, "Decode", 0, running_req=2, queue_req=1 if i == 0 else 0, gen=50.0, acc=3.0))
    lines += [finish(T + 1.6, "a", 2000, 0, out=11, acc=3.0), finish(T + 1.7, "b", 2000, 0, out=11, acc=2.0)]
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "server.log"
        log.write_text("".join(lines))
        r = e2e.decompose(str(log), 2000)
        x = r["ranks"]["0"]
        assert (x["max_running"], x["max_queue_on_decode_lines"], x["full_batch"]) == (2, 1, 2)
        assert x["full_batch_line_gap_s"]["n"] == 5 and abs(x["full_batch_line_gap_s"]["median"] - 0.2) < 1e-6
        assert r["requeststats"]["acc_len"]["n_below_3"] == 1
        r["label"] = "p1"
        row = e2e.markdown([r], log_interval=10).splitlines()[2]
        assert row.startswith("| p1 | 1.70 | 2 | 0.40 = 4 x 100.0 ") and "| 20.0 |" in row
        bj = Path(d) / "benchmark.json"
        bj.write_text(json.dumps({"results": [
            {"phase": "w", "output_dir": "/o/w", "started_at": ts(T - 1), "finished_at": ts(T + 0.35)},
            {"phase": "m", "output_dir": "/o/m", "started_at": ts(T + 0.35), "finished_at": ts(T + 5)}]}))
        windows = e2e.phase_windows(str(bj))
        paths = e2e.write_slices([str(log)], windows, str(Path(d) / "slices"))
        assert [len(Path(p).read_text().splitlines()) for p in paths] == [4, 8]
        bj.write_text(json.dumps({"results": [  # a matrix ladder: one phase, two concurrencies
            {"phase": "m", "concurrency": 1, "output_dir": "/o/m1", "started_at": ts(T - 1), "finished_at": ts(T + 0.35)},
            {"phase": "m", "concurrency": 2, "output_dir": "/o/m2", "started_at": ts(T + 0.35), "finished_at": ts(T + 5)}]}))
        windows = e2e.phase_windows(str(bj))
        assert [w[0] for w in windows] == ["m-c1", "m-c2"]
        paths = e2e.write_slices([str(log)], windows, str(Path(d) / "ladder"))
        assert [Path(p).name for p in paths] == ["m-c1.log", "m-c2.log"]
        assert [len(Path(p).read_text().splitlines()) for p in paths] == [4, 8]
        bj.write_text(json.dumps({"results": [{"phase": "w", "output_dir": "/o/w"}]}))
        try:
            e2e.phase_windows(str(bj))
        except SystemExit as exc:
            assert "started_at" in str(exc)
        else:
            raise AssertionError("phases without times must be refused")


def test_benchmark_json_repeated_phase_slices_per_concurrency() -> None:
    """A matrix benchmark.json repeats a phase at each concurrency: one slice and one row per window."""
    e2e = load("e2e_decompose.py")
    T = 1_800_000_000.0
    lines = []
    for w, (t0, n) in enumerate(((T, 1), (T + 10, 2))):  # window w: n requests of 2 chunks of 1000, 3 decode lines
        for i in range(2 * n):
            lines.append(batch(t0 + 0.1 * i, "Prefill", 0, new_seq=1, new_token=1000, running_req=n))
        for i in range(3):
            lines.append(batch(t0 + 0.5 + 0.2 * i, "Decode", 0, running_req=n, gen=50.0, acc=3.0))
        lines += [finish(t0 + 0.9, f"r{w}{k}", 2000, 0, out=11, acc=3.0) for k in range(n)]
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "server.log"
        log.write_text("".join(lines))
        bj = Path(d) / "benchmark.json"
        bj.write_text(json.dumps({"results": [
            {"phase": "measured-1", "concurrency": c, "output_dir": f"{d}/o{c}",
             "started_at": ts(t0 - 0.5), "finished_at": ts(t0 + 5)} for c, t0 in ((1, T), (2, T + 10))]}))
        assert [w[0] for w in e2e.phase_windows(str(bj))] == ["measured-1-c1", "measured-1-c2"]
        slices, out = Path(d) / "slices", Path(d) / "out.json"
        proc = subprocess.run([sys.executable, str(HERE / "e2e_decompose.py"), "--benchmark-json", str(bj),
                               "--server-log", str(log), "--slices-dir", str(slices), "--out-json", str(out),
                               "--prompt-tokens", "2000", "--markdown"], capture_output=True, text=True, check=True)
        assert sorted(p.name for p in slices.iterdir()) == ["measured-1-c1.log", "measured-1-c2.log"]
        assert [len((slices / f).read_text().splitlines()) for f in ("measured-1-c1.log", "measured-1-c2.log")] == [6, 9]
        assert [r["label"] for r in json.loads(out.read_text())] == ["measured-1-c1", "measured-1-c2"]
        rows = [x for x in proc.stdout.splitlines() if x.startswith("| measured-1")]
        assert [x.split(" | ")[0] for x in rows] == ["| measured-1-c1", "| measured-1-c2"]
        assert [x.split(" | ")[2] for x in rows] == ["1", "2"]  # requests per rank: each row its own window
        # a phase that does not repeat keeps its name next to repeated ones; a same-concurrency repeat is refused
        res = json.loads(bj.read_text())["results"]
        bj.write_text(json.dumps({"results": [dict(res[0], phase="warmup-1")] + res}))
        assert [w[0] for w in e2e.phase_windows(str(bj))] == ["warmup-1", "measured-1-c1", "measured-1-c2"]
        bj.write_text(json.dumps({"results": [res[0], res[0]]}))
        try:
            e2e.phase_windows(str(bj))
        except SystemExit as exc:
            assert "measured-1-c1" in str(exc)
        else:
            raise AssertionError("two windows of one phase and concurrency must be refused")


def test_markdown_without_request_prompt_length() -> None:
    # No finished request of >= 1000 prompt tokens: requests per rank is unknown (None), printed "-".
    e2e = load("e2e_decompose.py")
    T = 1_800_000_000.0
    lines = [batch(T + 0.1 * i, "Prefill", 0, new_seq=1, new_token=1000, running_req=2) for i in range(4)]
    lines += [batch(T + 0.4 + 0.2 * i, "Decode", 0, running_req=2, gen=50.0, acc=3.0) for i in range(6)]
    lines += [finish(T + 1.6, "a", 500, 0, out=11, acc=3.0), finish(T + 1.7, "b", 500, 0, out=11, acc=2.0)]
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "server.log"
        log.write_text("".join(lines))
        r = e2e.decompose(str(log))
        assert r["request_prompt_tokens"] is None and r["ranks"]["0"]["requests_by_prefill_tokens"] is None
        r["label"] = "p1"
        row = e2e.markdown([r], log_interval=10).splitlines()[2]
        assert row.startswith("| p1 | 1.40 | - | 0.40 = 4 x 100.0 "), row


def test_prefill_to_decode_gap_reports_stall_lines() -> None:
    e2e = load("e2e_decompose.py")
    T = 1_800_000_000.0
    lines = []
    for r, stall in ((0, 0.0), (1, 19.0)):  # rank 1: 19 s between its last chunk and its first Decode line
        for i in range(4):
            lines.append(batch(T + 0.05 * i, "Prefill", r, new_seq=1, new_token=1000, running_req=1))
        for i in range(5):
            lines.append(batch(T + 0.2 + stall + 0.5 * i, "Decode", r, running_req=1, gen=80.0))
    lines += [finish(T + 22.0, "a", 4000, 0, out=11), finish(T + 22.1, "b", 4000, 0, out=11)]
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "server.log"
        log.write_text("".join(sorted(lines, key=lambda s: s.split()[1])))
        r = e2e.decompose(str(log), 4000)
        g0, g1 = r["ranks"]["0"]["prefill_to_decode_gap_s"], r["ranks"]["1"]["prefill_to_decode_gap_s"]
        assert g0["n"] == 1 and g0["stalls"] == [] and abs(g0["max"] - 0.05) < 1e-6
        assert abs(g1["max"] - 19.05) < 1e-6 and len(g1["stalls"]) == 1
        assert g1["max_prefill_line_utc"] == ts(T + 0.15) and g1["stalls"][0]["decode_line_utc"] == ts(T + 19.2)


def test_prefill_to_decode_gap_per_ladder_point_slice() -> None:
    """--benchmark-json slices a matrix ladder per (phase, concurrency); each slice carries its own record."""
    e2e = load("e2e_decompose.py")
    T = 1_800_000_000.0
    lines = []
    for t, stall in ((T, 0.0), (T + 100.0, 19.0)):  # c1 at T without a stall, c2 at T + 100 s with a 19 s stall
        for i in range(4):
            lines.append(batch(t + 0.05 * i, "Prefill", 0, new_seq=1, new_token=1000, running_req=1))
        for i in range(5):
            lines.append(batch(t + 0.2 + stall + 0.5 * i, "Decode", 0, running_req=1, gen=80.0))
        lines.append(finish(t + stall + 3.0, f"r{t}", 4000, 0, out=11))
    with tempfile.TemporaryDirectory() as d:
        log, bj, out = Path(d) / "server.log", Path(d) / "benchmark.json", Path(d) / "out.json"
        log.write_text("".join(lines))
        bj.write_text(json.dumps({"results": [
            {"phase": "measured-1", "concurrency": c, "output_dir": str(Path(d) / f"c{c}"),
             "started_at": ts(t - 1), "finished_at": ts(t + 50)} for c, t in ((1, T), (2, T + 100.0))]}))
        argv = sys.argv
        sys.argv = ["e2e_decompose.py", "--benchmark-json", str(bj), "--server-log", str(log),
                    "--slices-dir", str(Path(d) / "slices"), "--out-json", str(out)]
        try:
            e2e.main()
        finally:
            sys.argv = argv
        runs = {r["label"]: r["ranks"]["0"]["prefill_to_decode_gap_s"] for r in json.loads(out.read_text())}
        assert sorted(runs) == ["measured-1-c1", "measured-1-c2"]
        assert runs["measured-1-c1"]["n"] == 1 and runs["measured-1-c1"]["stalls"] == []
        c2 = runs["measured-1-c2"]
        assert c2["n"] == 1 and abs(c2["max"] - 19.05) < 1e-6
        assert [x["decode_line_utc"] for x in c2["stalls"]] == [ts(T + 100.0 + 19.2)]


def test_fmt_none() -> None:
    e2e = load("e2e_decompose.py")
    assert (e2e.fmt(None, ".1f"), e2e.fmt(2.25, ".1f")) == ("-", "2.2")


def test_chunk_model_fit_and_waves() -> None:
    e2e = load("e2e_decompose.py")
    rank = lambda sizes, gap, acc: {"prefill_time_s": 1.0, "decode_time_s": 1.0,  # noqa: E731
                                    "chunk_time_by_size_median_s": sizes,
                                    "full_batch_line_gap_s": {"median": gap}, "full_batch_accept_len_line_mean": acc}
    runs = [{"label": "measured-1-c1", "ranks": {"0": rank({"1000": 0.03}, 0.4, 5.0)}},
            {"label": "measured-2-c1", "ranks": {"0": rank({"2000": 0.05}, 0.4, 5.0)}},
            {"label": "warmup-1-c1", "ranks": {"0": rank({"2000": 9.0}, 9.0, 1.0)}}]
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "runs.json"
        path.write_text(json.dumps(runs))
        a, b, pts = e2e.fit_chunk_line(e2e.measured_runs([str(path)]))
        assert (round(a * 1e3, 6), round(b * 1e6, 6), pts) == (10.0, 20.0, {1000: 0.03, 2000: 0.05})
        # 2 prompts of 2500 tokens, 1000-token chunks, one group: chunks end at 30,60,90,120,(rem 1000)150 ms;
        # prompt 1 ends in chunk 3 (90 ms), prompt 2 in chunk 5 (150 ms)
        end, own = e2e.chunk_wave(0.01, 20e-6, 1000, 1, 2, 2500)
        assert (round(end, 6), round(own, 6)) == (0.15, 0.12)
        # two groups: one prompt each, 3 chunks: 2 x 30 + t(500) = 20 ms -> 80 ms
        assert [round(x, 6) for x in e2e.chunk_wave(0.01, 20e-6, 1000, 2, 2, 2500)] == [0.08, 0.08]
        res = e2e.chunk_model([("M", str(path))], [("S", "10:40")], [("base", "M:1000:1:M"), ("slow", "S:1000:1:M")],
                              [1], 2500, 11, 40)
        base, slow = res["rows"]
        assert round(base["decode_s"], 6) == round(10 / 5.0 * 0.01, 6)
        assert slow["tok_per_s_ratio_to_first"] < 1 and base["tok_per_s_ratio_to_first"] == 1
        assert "| base | M | 1000 | 1 | 1 |" in e2e.chunk_model_markdown(res)
        # spread: one point per size here, so the envelope is the line itself; fixed share 10 / 50 at 2000 tokens
        sp = res["models"]["M"]["spread"]
        assert [round(x, 6) for x in sp["a_ms_range"]] == [10.0, 10.0] and sp["fixed_share_at"] == 2000
        assert round(res["models"]["M"]["fixed_share"], 6) == 0.2
    # two repetitions per size: 1000 -> 30/40 ms, 2000 -> 50 ms; lines (10 ms, 20 us) and (30 ms, 10 us)
    sp = e2e.fit_chunk_line_spread([
        {"label": "measured-1-c1", "ranks": {"0": rank({"1000": 0.03, "2000": 0.05}, 0.4, 5.0)}},
        {"label": "measured-2-c1", "ranks": {"0": rank({"1000": 0.04}, 0.4, 5.0)}},
        {"label": "measured-2-c2", "ranks": {"0": rank({"2000": 0.05}, 0.4, 5.0)}}])
    assert [round(x, 6) for x in sp["a_ms_range"]] == [10.0, 30.0]
    assert [round(x, 6) for x in sp["b_us_per_token_range"]] == [10.0, 20.0]
    assert [round(x, 6) for x in sp["fixed_share_range"]] == [0.2, 0.6] and sp["combinations"] == 4
    assert e2e.run_repetition({"label": "measured"}) == 1 and e2e.run_repetition({"label": "measured-3-c16"}) == 3


def test_predict_terms_and_whatifs() -> None:
    e2e = load("e2e_decompose.py")
    rank = lambda p, d, i, gap: {"prefill_time_s": p, "decode_time_s": d, "idle_s": i,
                                 "decode_line_interval_median_s": gap}
    runs = {"a": [{"server_span_s": 12.0, "ranks": {"0": rank(8.0, 3.0, 1.0, 0.02)}, "requeststats": {"acc_len_mean": None}}],
            "b": [{"server_span_s": 9.0, "ranks": {"0": rank(6.0, 3.0, 0.0, 0.04)}, "requeststats": {"acc_len_mean": 2.0}}]}
    with tempfile.TemporaryDirectory() as d:
        csvs = {}
        for name, rate in (("a", 400.0), ("b", 500.0)):
            p = Path(d) / f"{name}-benchmark.json"
            p.write_text(json.dumps(prefill_benchmark(1000, {2: rate, 4: 1.0})))
            csvs[name] = str(p)
        res = e2e.predict(runs, csvs, [("a-fast", "a", 1.0)], {"b": 4.0}, requests=4, prompt_tokens=1000,
                          output_tokens=11, concurrency=2, interval=10)
    # 2 waves x 10 steps; a: step 2 ms, core 40 ms, tail 2.96 s; b: step 4 ms / acceptance 2, tail 2.96 s
    assert res["workload"]["decode_steps"] == 20
    p = res["predictions"][0]
    assert (p["prefill_s"], p["decode_s"], [round(x, 9) for x in p["residuals_s"]]) == (10.0, 0.02, [1.98])
    w = {x["name"]: round(x["span_s"], 6) for x in res["whatif"]}
    assert w["a as measured (model check)"] == 12.0
    assert w["a with b's end-to-end prefill time"] == 6.0 + 3.0 + 1.0
    assert w["b with a's end-to-end decode time"] == 6.0 + 3.0 + 0.0
    assert w["b with a's prefill-ladder rate"] == 4000 / 400 + 3.0
    assert w["a, decode at a-fast (1 ms per output token)"] == round(8.0 + 0.02 + (3.0 - 0.04) + 1.0, 6)
    assert w["b, acceptance 4 at the measured step time"] == round(6.0 + 20 / 4 * 0.004 + (3.0 - 0.04), 6)


def prefill_benchmark(prompt_tokens, rates):
    """The fields of a run_evalscope_matrix.py --prefill-summary benchmark.json that --prefill reads."""
    stat = lambda v: {"median": v, "min": v, "max": v}  # noqa: E731
    return {"prompt_tokens": prompt_tokens, "results": [],
            "prefill_summary": [{"concurrency": c, "repetitions": 3, "prompt_tokens_per_request": [prompt_tokens],
                                 "ttft_mean_s": stat(1.0), "ttft_max_s": stat(1.0), "last_first_token_s": stat(1.0),
                                 "prefill_tok_per_s": stat(r), "send_spread_s": stat(0.0)} for c, r in rates.items()]}


def test_prefill_rate_reads_matrix_prefill_summary_and_refuses_mismatches() -> None:
    e2e = load("e2e_decompose.py")
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "benchmark.json"
        p.write_text(json.dumps(prefill_benchmark(8000, {1: 9000.0, 4: 20000.0})))
        assert e2e.prefill_rate(str(p), 8000, 4) == 20000.0
        for args, word in (((8000, 2), "concurrency 2"), ((50000, 1), "prompt_tokens")):
            try:
                e2e.prefill_rate(str(p), *args)
            except SystemExit as exc:
                assert word in str(exc)
            else:
                raise AssertionError(f"{args} must be refused")
        p.write_text(json.dumps({"prompt_tokens": 8000, "results": []}))
        try:
            e2e.prefill_rate(str(p), 8000, 1)
        except SystemExit as exc:
            assert "--prefill-summary" in str(exc)
        else:
            raise AssertionError("a benchmark.json without prefill_summary must be refused")


def test_tpot_from_number_or_retained_kv_repetition_table() -> None:
    e2e = load("e2e_decompose.py")
    assert e2e.tpot_ms("12.5") == 12.5
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "repetitions.csv"  # columns as report_retained_kv.py --repetitions-only writes them
        p.write_text("point,batch_size,per_rank_batch,repetitions,decode_context_min,decode_context_max,"
                     "decode_tpot_ms_median,decode_tpot_ms_min,decode_tpot_ms_max\n"
                     "b64-c50000,64,16,3,50000,50500,7.25,7.0,7.5\n"
                     "b8-c50000,8,2,3,50000,50500,,,\n")
        assert e2e.tpot_ms(f"{p}@b64-c50000") == 7.25
        for point, word in (("b8-c50000", "no decode_tpot_ms_median"), ("b1", "no point")):
            try:
                e2e.tpot_ms(f"{p}@{point}")
            except SystemExit as exc:
                assert word in str(exc)
            else:
                raise AssertionError(point)


def stalled_decode_log(T):
    """One request on one rank: a Prefill line, a Decode line right after it, 11 clean Decode-line gaps of
    40 rounds of 10 ms, then one stalled gap of 2 s. Returns (lines, time of the last Decode line)."""
    dec = lambda t, seq: batch(t, "Decode", 0, running_req=1, gen=400.0, acc=4.0, seq=seq)  # noqa: E731
    lines = [batch(T, "Prefill", 0, new_seq=1, new_token=300, cached_token=300000, running_req=1)]
    t = T + 0.01
    lines.append(dec(t, 300300))  # dispatched right after the prefill: the next gap holds the prefill
    t += 0.6; lines.append(dec(t, 300400))
    for i in range(10):  # 40 rounds of 10 ms per line
        t += 0.4; lines.append(dec(t, 300500 + i))
    t += 2.0; lines.append(dec(t, 300600))  # stalled interval
    return lines, t


def test_window_finish_line_splits_decode_from_idle() -> None:
    """Agentic window mode on a single-rank log: a Finish line splits decode from idle."""
    e2e = load("e2e_decompose.py")
    T = 1_800_000_000.0
    lines, t = stalled_decode_log(T)
    lines.append(finish_acc(t + 0.1, "r", 4.0))
    lines.append(batch(t + 5.0, "Prefill", 0, new_seq=1, new_token=200, cached_token=300600, running_req=1))
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "server.log"
        log.write_text("".join(lines))
        r = e2e.decompose(str(log), window=(T - 1, T + 30))
        y = r["ranks"]["0"]
        assert abs(y["idle_between_waves_s"] - 4.9) < 1e-4  # Finish at t+0.1 to the next Prefill at t+5.0


def test_step_table_bins_long_gaps_and_post_prefill() -> None:
    """--step-table: clean Decode gaps give the step by batch/context, the gap right after a Prefill
    line is kept out of the bins, and a stalled clean gap is listed with its excess."""
    e2e = load("e2e_decompose.py")
    T = 1_800_000_000.0
    lines, _ = stalled_decode_log(T)
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "server.log"
        log.write_text("".join(lines))
        x = e2e.step_table(str(log), 40, (T - 1, T + 30))["ranks"]["0"]
        row = x["clean_steps"]["bs1/256k-512k"]
        assert abs(row["step_ms_median"] - 10.0) < 1e-3 and row["accept_len_mean"] == 4.0
        assert abs(row["ms_per_token_per_request"] - 2.5) < 1e-3
        assert x["post_prefill_gaps"] == 1
        assert x["long_clean_gaps"]["n"] == 1 and abs(x["long_clean_gaps"]["excess_s"] - 1.6) < 1e-4


def test_step_table_mix_rounds_when_no_clean_decode_gap_exists() -> None:
    """--step-table on a mixed-round rank: every round is a Mix line, so no clean Decode gap exists; the
    rank says why, and mix_rounds bins the Mix -> Mix gaps by decode rows and pools the full-budget ones."""
    e2e = load("e2e_decompose.py")
    T = 1_800_000_000.0
    lines, t = [], T
    for i in range(9):  # 4 decode rows + a 2044-token chunk (full budget 2048) every 300 ms, then 3 lighter rounds
        full = i < 6
        lines.append(batch(t, "Mix", 0, new_seq=1, new_token=2048 if full else 1000, running_req=5, seq=100000))
        t += 0.3 if full else 0.1
    lines.append(batch(t, "Decode", 0, running_req=4, gen=100.0, seq=100000))
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "server.log"
        log.write_text("".join(lines))
        st = e2e.step_table(str(log), 40, (T - 1, T + 30))
        x = st["ranks"]["0"]
        assert x["clean_all"]["n"] == 0 and "RECIPE_DECODE_LOG_INTERVAL=1" in x["no_clean_reason"]
        m = x["mix_rounds"]
        assert m["budget_tokens"] == 2048 and m["upper_bound"] is True
        assert m["bins"]["d4/64k-128k"]["n"] == 8 and m["full_budget"]["n"] == 6
        assert abs(m["full_budget"]["round_ms_median"] - 300.0) < 1e-3
        assert abs(m["all"]["round_ms_median"] - 300.0) < 1e-3
        md = e2e.step_markdown(st)
        assert "| 0 | none | 0 | no clean Decode-to-Decode gap" in md
        assert "| 0 | full budget (2048 tokens) | 6 | 300.00 [300.00, 300.00] |" in md, md
        assert "all (upper bound: decode-log-interval > 1) | 8 |" in md


def test_window_finish_split_needs_every_running_request_finished() -> None:
    """Two requests running, one Finish line between two Decode lines: the other request keeps
    decoding, so the gap stays decode (no idle); after the second Finish the wait is idle."""
    e2e = load("e2e_decompose.py")
    T = 1_800_000_000.0
    lines = [batch(T, "Prefill", 0, new_seq=2, new_token=2000, running_req=2),
             batch(T + 1.0, "Decode", 0, running_req=2, gen=400.0),
             finish_acc(T + 1.5, "a", 3.0),
             batch(T + 2.0, "Decode", 0, running_req=1, gen=200.0),
             finish_acc(T + 2.5, "b", 3.0),
             batch(T + 6.0, "Prefill", 0, new_seq=1, new_token=1000, running_req=1)]
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "server.log"
        log.write_text("".join(lines))
        y = e2e.decompose(str(log), window=(T, T + 6.0))["ranks"]["0"]
        assert abs(y["idle_between_waves_s"] - 3.5) < 1e-4  # only (T+2.5, T+6.0]


def test_aiperf_window_is_the_profiling_phase() -> None:
    e2e = load("e2e_decompose.py")
    recs = [{"metadata": {"benchmark_phase": "warmup", "request_start_ns": 1_000_000_000, "request_end_ns": 2_000_000_000}},
            {"metadata": {"benchmark_phase": "profiling", "request_start_ns": 5_000_000_000, "request_end_ns": 7_500_000_000}},
            {"metadata": {"benchmark_phase": "profiling", "request_start_ns": 6_000_000_000, "request_end_ns": 9_250_000_000}}]
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "profile_export.jsonl"
        p.write_text("".join(json.dumps(r) + "\n" for r in recs))
        assert e2e.aiperf_window(str(p)) == (5.0, 9.25)
        # as InferenceX counts records: no benchmark_phase is profiling, an errored record is dropped
        recs += [{"metadata": {"request_start_ns": 4_000_000_000, "request_end_ns": 9_000_000_000}},
                 {"error": {"code": 500}, "metadata": {"benchmark_phase": "profiling", "request_start_ns": 6_000_000_000,
                                                       "request_end_ns": 12_000_000_000}}]
        p.write_text("".join(json.dumps(r) + "\n" for r in recs) + "\n")
        assert e2e.aiperf_window(str(p)) == (4.0, 9.25)


def test_agentic_c1_window_places_short_turns_and_client_gaps() -> None:
    """AgentX at C=1 on one rank (Finish lines with Accept_num_tokens_avg only): with the AIPerf window, a
    short turn's Prefill -> next Prefill gap and a long turn's last Decode -> next Prefill gap end decode at
    the turn's Finish line, so prefill is the chunks, decode the rounds and the client gaps idle; the only
    loss is the last turn's rounds after its last Decode line (no RequestStats token counts for a tail)."""
    e2e = load("e2e_decompose.py")
    with tempfile.TemporaryDirectory() as d:
        truth = write_agentic_c1(d)
        log, pe = Path(d) / "server.log", Path(d) / "profile_export.jsonl"
        win = e2e.aiperf_window(str(pe))
        assert win == truth["window"]
        y = e2e.decompose(str(log), window=win)["ranks"]["0"]
        tail = 10 * truth["decode_step_s"]  # last turn: 250 rounds, Decode lines every 40
        assert abs(y["prefill_time_s"] - truth["prefill_s"]) < 1e-4
        assert abs(y["decode_time_s"] - (truth["decode_s"] - tail)) < 1e-4
        assert abs(y["idle_between_waves_s"] - 33.5) < 1e-4  # the client gaps after every Finish
        assert y["prefill_stalls"]["n_gaps_gt_2x_median"] == 0 and y["chunk_time_s"]["n"] == 4
        fs = y["finish_split_gaps"]  # 6 turns before the last: 3 short (from their Prefill), 3 from a Decode line
        assert (fs["n"], fs["from_prefill"]) == (6, 3) and abs(fs["idle_s"] - 33.5) < 1e-4
        assert abs(fs["prefill_s"] - 3 * 0.125) < 1e-4 and abs(fs["decode_s"] - (20 + 35 + 10 + 3 * 10) * 0.01066) < 1e-4
        assert e2e.decompose(str(log))["ranks"]["0"]["finish_split_gaps"] is None  # start/end rules: no split
        st = e2e.step_table(str(log), 40, win)["ranks"]["0"]
        assert {k: (v["n"], round(v["step_ms_median"], 3)) for k, v in st["clean_steps"].items()} == {
            "bs1/256k-512k": (9, 10.66), "bs1/512k-1024k": (22, 10.66)}
        pool = st["clean_all"]
        assert pool["n"] == 31 and abs(pool["step_ms_median"] - 10.66) < 1e-3 and pool["accept_len_mean"] == 3.5
        assert abs(pool["ms_per_token_per_request"] - 10.66 / 3.5) < 1e-3
        md = e2e.step_markdown(e2e.step_table(str(log), 40, win)).splitlines()
        assert md[-1].startswith("| 0 | all | 31 | 10.66 [10.66, 10.66] | 3.50 | 3.05 |"), md[-1]


def _gap_bench(ttft, tpot, out=11, phases=None):
    """A matrix benchmark.json with one warmup row and one measured row per repetition at C=1."""
    def summ(t, p):
        return {"Avg TTFT (ms)": t, "Avg TPOT (ms)": p, "Avg Latency (s)": (t + (out - 1) * p) / 1e3,
                "Avg Output Tokens": out, "Output Throughput (tok/s)": 100.0}
    res = [{"phase": "warmup-1", "concurrency": 1, "summary": summ(1.0, 1.0)}]
    phases = phases or [f"measured-{i + 1}" for i in range(len(ttft))]
    for ph, t, p in zip(phases, ttft, tpot):
        res.append({"phase": ph, "concurrency": 1, "summary": summ(t, p)})
    return {"prompt_tokens": 100, "output_tokens": out, "results": res}


def _split(e2e, d, a, b):
    (d / "a.json").write_text(json.dumps(a))
    (d / "b.json").write_text(json.dumps(b))
    return e2e.accept_split([("B", str(d / "b.json")), ("A", str(d / "a.json"))], None, None)


def test_accept_split_ttft_and_decode_parts_without_a_decomposition() -> None:
    e2e = load("e2e_decompose.py")
    with tempfile.TemporaryDirectory() as d:
        res = _split(e2e, Path(d), _gap_bench([300, 310, 320], [12, 12, 13]), _gap_bench([100, 100, 100], [10, 10, 10]))
    row = res["summary"][0]
    assert row["repetitions"] == 3 and row["split_incomplete"] == 3 and row["accept_part_ms"] is None
    assert row["ttft_part_ms"] == {"median": 210, "min": 200, "max": 220, "n": 3}
    assert row["decode_part_ms"] == {"median": 20, "min": 20, "max": 30, "n": 3}  # O - 1 = 10 x dTPOT
    assert row["latency_gap_ms"]["median"] == 230 and len(res["pairs"]) == 4  # the warmup pair is listed too


def test_accept_split_is_a_median_of_per_repetition_differences() -> None:
    """TTFT A = 1, 2, 10 and B = 0, 9, 10 at repetitions 1..3: the per-repetition differences 1, -7, 0 have
    median 0 (the difference of the medians, 2 - 9 = -7, mixes repetitions). measured-10 pairs with
    measured-10 whatever the order in the file."""
    e2e = load("e2e_decompose.py")
    with tempfile.TemporaryDirectory() as d:
        res = _split(e2e, Path(d), _gap_bench([10, 1, 2], [2.0] * 3, phases=["measured-10", "measured-1", "measured-2"]),
                     _gap_bench([0, 9, 10], [2.0] * 3, phases=["measured-1", "measured-2", "measured-10"]))
        assert res["summary"][0]["ttft_part_ms"] == {"median": 0, "min": -7, "max": 1, "n": 3}
        # differing output lengths give no parts
        diff = _split(e2e, Path(d), _gap_bench([5], [2.0], out=500), _gap_bench([1], [2.0], out=11))
    pair = diff["pairs"][1]
    assert pair["split_incomplete"] == "output lengths differ: 500 vs 11" and "decode_part_ms" not in pair


def test_accept_split_cli_without_a_decomposition_writes_json() -> None:
    e2e = load("e2e_decompose.py")
    with tempfile.TemporaryDirectory() as d:
        a, b, out = Path(d) / "a.json", Path(d) / "b.json", Path(d) / "gap.json"
        a.write_text(json.dumps(_gap_bench([300], [12])))
        b.write_text(json.dumps(_gap_bench([100], [10])))
        argv = sys.argv
        sys.argv = ["e2e_decompose.py", "--accept-split", f"TP4={b}", "--accept-split", f"EP4={a}", "--out-json", str(out)]
        try:
            e2e.main()
        finally:
            sys.argv = argv
        r = json.loads(out.read_text())
    assert r["reference"] == "TP4" and r["summary"][0]["ttft_part_ms"]["median"] == 200


def _sample(t, busy, cu, sdma=0):
    """One gpu_admission.py sample: 4 GPUs, one own KFD process per GPU (KFD PID 100+g, own PID 200+g)."""
    return {"t": t, "utc": ts(t), "busy": {str(g): busy[g] for g in range(4)},
            "kfd": {str(100 + g): {str(g): {"cu_occupancy": cu[g], "queues": 6, "sdma_us": sdma, "vram": 285 << 30}}
                    for g in range(4)},
            "own": {str(200 + g): {"comm": "tokenspeed::sch", "drm_vram": 289 << 30, "kfd_open": True, "pgid": 1}
                    for g in range(4)} | {"300": {"comm": "foreign", "drm_vram": 10 << 30, "kfd_open": True, "pgid": 2}}}


def test_samples_attach_gpu_activity_to_stall() -> None:
    """--samples: during a 19 s stall of rank 1, GPU 1 is idle and the other three spin at cu_occupancy 32."""
    e2e = load("e2e_decompose.py")
    T = 1_800_000_000.0
    lines = []
    for i in range(4):
        lines.append(batch(T + 0.05 * i, "Prefill", 1, new_seq=1, new_token=1000, running_req=1))
    for i in range(5):
        lines.append(batch(T + 0.2 + 19.0 + 0.5 * i, "Decode", 1, running_req=1, gen=80.0))
    lines.append(finish(T + 22.0, "a", 4000, 0, out=11))
    samples = []
    for k in range(-6, 48):  # every 0.5 s from T - 3 s to T + 23.5 s
        t = T + 0.5 * k
        if T + 0.15 < t < T + 19.2:  # stall: rank 1's GPU idle, its peers in a spinning exchange kernel
            samples.append(_sample(t, [100, 0, 100, 100], [32, 0, 32, 32], sdma=5))
        else:
            samples.append(_sample(t, [100, 100, 100, 100], [40, 60, 30, 50], sdma=5))
    samples.insert(10, samples[10])  # a duplicate (two files covering the same time) is dropped
    with tempfile.TemporaryDirectory() as d:
        log, sj, out = Path(d) / "server.log", Path(d) / "samples.jsonl", Path(d) / "out.json"
        log.write_text("".join(lines))
        sj.write_text("".join(json.dumps(s) + "\n" for s in samples))
        argv = sys.argv
        sys.argv = ["e2e_decompose.py", "--log", str(log), "--prompt-tokens", "4000", "--samples", str(sj),
                    "--out-json", str(out)]
        try:
            e2e.main()
        finally:
            sys.argv = argv
        st = json.loads(out.read_text())[0]["ranks"]["1"]["prefill_to_decode_gap_s"]["stalls"][0]
        ga = st["gpu_activity"]
        assert ga["own_kfd_pids"] == ["100", "101", "102", "103"]
        assert ga["before_prefill"]["state"] == "all-busy" and ga["after_decode"]["state"] == "all-busy"
        stall = ga["stall"]
        assert stall["state"] == "mixed" and stall["idle_gpus"] == ["1"] and stall["busy_gpus"] == ["0", "2", "3"]
        assert stall["gpus"]["1"]["cu_occupancy_max"] == 0 and stall["gpus"]["1"]["busy_mean"] == 0
        assert stall["gpus"]["0"]["cu_occupancy_mean"] == 32 and stall["gpus"]["0"]["sdma_us_delta"] == 0
        assert stall["n_samples"] == len([s for s in samples[:10] + samples[11:]
                                          if T + 0.15 + 1.0 <= s["t"] <= T + 19.2 - 1.0 - 0.5])
        assert ga["before_prefill"]["n_samples"] == 4  # T - 1.85 .. T + 0.15
        tl = ga["stall_timeline"]
        assert [x["gpus"]["1"] for x in tl] == [[True, 60], [False, 0], [True, 60]]
        assert tl[1]["utc"] == ts(T + 0.5) and tl[2]["utc"] == ts(T + 19.5) and tl[1]["gpus"]["0"] == [True, 32]


def test_point_table_busiest_rank_upper_median_round_and_p2d_max() -> None:
    e2e = load("e2e_decompose.py")

    def rank(tp, td, chunks, cmed, gap, p2d):
        return {"prefill_time_s": tp, "decode_time_s": td, "prefill_chunks": chunks,
                "chunk_time_s": {"median": cmed}, "full_batch_line_gap_s": {"median": gap},
                "prefill_to_decode_gap_s": {"max": p2d}}

    runs = [{"label": "measured-1-c4", "ranks": {
        "0": rank(1.0, 2.0, 13, 0.1, 0.8, 0.4), "1": rank(1.5, 2.0, 14, 0.11, 0.6, 2.5),
        "2": rank(1.0, 1.0, 12, 0.1, None, None), "3": rank(1.0, 1.0, 12, 0.1, 0.7, 0.3)}},
        {"label": "load", "ranks": {}}]
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "runs.json"
        p.write_text(json.dumps(runs))
        rows = e2e.point_table([str(p)], 40)
    assert len(rows) == 1  # a run without ranks is skipped
    x = rows[0]
    assert (x["busiest_rank"], x["prefill_chunks"]) == ("1", 14)
    assert abs(x["chunks_x_median_s"] - 14 * 0.11) < 1e-12
    # ranks with a gap: 0.6, 0.7, 0.8 s / 40 -> upper median (element 3 // 2) = 0.7 / 40
    assert set(x["decode_round_s_by_rank"]) == {"0", "1", "3"}
    assert abs(x["decode_round_s_upper_median"] - 0.7 / 40) < 1e-12
    assert (x["prefill_to_decode_gap_max_s"], x["prefill_to_decode_gap_max_rank"]) == (2.5, "1")
    text = "\n".join(e2e.point_table_lines(rows))
    assert "| 1 | 14 x 110.0 = 1.54 | 17.5 (0:20.0, 1:15.0, 3:17.5) | 2.50 (1) |" in text


def test_gap_table_parts_ratios_matched_batch_and_largest_excess() -> None:
    e2e = load("e2e_decompose.py")

    def rank(tp, td, idle, unat, peer, chunks, tokens, lines=None, acc=3.5):
        return {"prefill_time_s": tp, "decode_time_s": td, "idle_s": idle, "unattributed_s": unat, "peer_wait_s": peer,
                "interval_fit_residual_s": 0.0, "prefill_chunks": chunks, "prefill_tokens": tokens,
                "decode_lines": lines, "decode_tokens_logged": 4000.0, "avg_accept_len_line_mean": acc}

    def steps(bs_ms):
        return {"clean_steps": {f"bs{bs}/64k-128k": {"n": n, "step_ms_median": ms} for bs, (ms, n) in bs_ms.items()}}

    ref = {"engine": "sglang", "label": "r", "server_span_s": 100.0, "decode_log_interval": 40,
           "ranks": {"0": rank(20.0, 70.0, 5.0, 1.0, 4.0, 10, 1000), "1": rank(30.0, 60.0, 5.0, 1.0, 4.0, 20, 3000)},
           "server_metrics": {"ranks": {
               "0": {"prefill_rounds": 10, "decode_rounds": 1000, "tokens": {"prefill_compute": 1000, "prefill_cache": 9000, "decode": 3000},
                     "queue_time_s": {"mean": 0.5, "p90_estimate": 1.0}},
               "1": {"prefill_rounds": 20, "decode_rounds": 1000, "tokens": {"prefill_compute": 3000, "prefill_cache": 7000, "decode": 3000},
                     "queue_time_s": {"mean": 1.5, "p90_estimate": 2.0}}}},
           "interval_fit": {"valid": True, "coef_s": {"decode_round": 0.010, "decode_per_running": 0.001}},
           "step_table": {"ranks": {"0": steps({4: (14.0, 3), 8: (18.0, 1)}), "1": steps({4: (16.0, 1)})}}}
    x = {"engine": "tokenspeed", "label": "x", "server_span_s": 200.0, "decode_log_interval": 40,
         "ranks": {"0": rank(100.0, 60.0, 4.0, 36.0, 0.0, 50, 2000, lines=10), "1": rank(80.0, 80.0, 4.0, 36.0, 0.0, 30, 2000, lines=10)},
         "interval_fit": {"valid": False, "coef_s": {"decode_round": 0.050, "decode_per_running": 0.0002}},
         "step_table": {"ranks": {"0": steps({4: (28.0, 2), 6: (30.0, 1)})}}}
    pres = {"profile": {"ranks": {"0": {"running": {"median": 6, "max": 9}, "queue": {"share_gt0": 0.2, "max": 3},
                                        "kv": {"active_share_median": 0.05, "active_share_max": 0.1}},
                                  "1": {"running": {"median": 8, "max": 12}, "queue": {"share_gt0": 0.4, "max": 5},
                                        "kv": {"active_share_median": 0.07, "active_share_max": 0.2}}},
                        "all": {"cached_share": 0.96}}}
    with tempfile.TemporaryDirectory() as d:
        pr, px, pp = Path(d) / "r.json", Path(d) / "x.json", Path(d) / "p.json"
        pr.write_text(json.dumps([ref])); px.write_text(json.dumps([x])); pp.write_text(json.dumps(pres))
        res = e2e.gap_table([("sgl", str(pr), None), ("ts", str(px), str(pp))])
        out = subprocess.run([sys.executable, str(HERE / "e2e_decompose.py"), "--gap-table", f"sgl={pr}",
                              "--gap-table", f"ts={px},{pp}"], capture_output=True, text=True, check=True).stdout
    row = {r["part"]: r for r in res["rows"]}
    assert row["prefill_time_s"]["values"] == [25.0, 90.0] and abs(row["prefill_time_s"]["ratio_to_ref"][0] - 3.6) < 1e-12
    assert row["prefill_time_share"]["values"] == [0.25, 0.45]
    assert row["decode_rounds"]["values"][0] == 2000  # SGLang: Prometheus decode rounds, summed over ranks
    assert row["decode_rounds"]["values"][1] == 10 * 40 + 10 * 40  # TokenSpeed: decode-only rounds = lines x 40
    # mean round over all rounds: window x ranks / (Prefill/Mix + decode-only rounds); per rank window / its rounds
    assert row["mean_round_ms"]["values"] == [1e3 * 100.0 * 2 / (30 + 2000), 1e3 * 200.0 * 2 / (80 + 800)]
    assert res["sides"][1]["ranks"]["0"]["mean_round_ms"] == 1e3 * 200.0 / (50 + 400)
    # running_source names the source of each value: X's pressure JSON; REF (no pressure, no gauge) has none
    xs, rs = res["sides"][1]["ranks"]["0"]["running_source"], res["sides"][0]["ranks"]["0"]["running_source"]
    assert xs == ("median " + e2e.RUNNING_SOURCES["pressure"] + "; max " + e2e.RUNNING_SOURCES["pressure"]), xs
    assert rs == "median " + e2e.RUNNING_SOURCES["missing"] + "; max " + e2e.RUNNING_SOURCES["missing"], rs
    # REF with the SGLang gauge: both from it; X without pressure: no median, the max from its own lines
    gauge = json.loads(json.dumps(ref))
    gauge["server_metrics"]["ranks"]["0"]["running"] = {"p50": 7, "max": 11}
    g0 = e2e.gap_parts(gauge)["ranks"]["0"]
    assert (g0["running_median"], g0["running_max"]) == (7, 11)
    assert g0["running_source"] == "median " + e2e.RUNNING_SOURCES["gauge"] + "; max " + e2e.RUNNING_SOURCES["gauge"]
    lines_only = json.loads(json.dumps(x))
    lines_only["ranks"]["0"]["max_running"] = 13
    x0 = e2e.gap_parts(lines_only)["ranks"]["0"]
    assert (x0["running_median"], x0["running_max"]) == (None, 13)
    assert x0["running_source"] == "median " + e2e.RUNNING_SOURCES["missing"] + "; max " + e2e.RUNNING_SOURCES["lines"]
    assert abs(row["decode_round_ms"]["values"][0] - 1e3 * 130.0 / 2000) < 1e-9
    assert abs(row["prefix_cached_share"]["values"][0] - 16000 / 20000) < 1e-12 and row["prefix_cached_share"]["values"][1] == 0.96
    assert row["queue_time_mean_s"]["values"] == [1.0, None] and row["running_max"]["values"][1] == 12
    assert row["kv_use_max"]["values"][1] == 0.2 and abs(row["kv_use_median"]["values"][1] - 0.06) < 1e-12
    # matched batch: only bs4 in both; REF n-weighted median of 14 (3) and 16 (1) is 14
    assert [(m["running"], m["step_ms"], m["n"]) for m in res["matched_batch_steps"]] == [(4, [14.0, 28.0], [4, 2])]
    f = res["fit_decode_round_ms_at_ref_running_median"]
    assert f["running"] is None and f["ms"] == [None, None]  # REF has no pressure: no running median
    e = res["largest_excess"][0]
    # share difference x X's window: prefill (0.45-0.25)x200 = +40, unattributed (0.18-0.01)x200 = +34
    assert e["largest"] == "prefill_time_s" and abs(e["excess_s_at_ref_share"]["unattributed_s"] - 34.0) < 1e-9
    assert "| prefill_time_s | 25.00 | 90.00 | 3.600 |" in out and "-> prefill_time_s" in out
    # with REF's pressure: REF's running median is the mean of its ranks' (10, 14) = 12, each fit's decode round there
    ref_pres = {"profile": {"ranks": {"0": {"running": {"median": 10, "max": 20}}, "1": {"running": {"median": 14, "max": 30}}},
                            "all": {}}}
    with tempfile.TemporaryDirectory() as d:
        pr, px, pp, prp = (Path(d) / n for n in ("r.json", "x.json", "p.json", "rp.json"))
        pr.write_text(json.dumps([ref])); px.write_text(json.dumps([x])); pp.write_text(json.dumps(pres))
        prp.write_text(json.dumps(ref_pres))
        f = e2e.gap_table([("sgl", str(pr), str(prp)), ("ts", str(px), str(pp))])["fit_decode_round_ms_at_ref_running_median"]
        assert f["running"] == 12 and abs(f["ms"][0] - 22.0) < 1e-9 and abs(f["ms"][1] - 52.4) < 1e-9
        assert f["valid"] == [True, False]
        # refusals: a decomposition of two runs, a pressure JSON of two windows
        two = Path(d) / "two.json"
        two.write_text(json.dumps([ref, ref]))
        for specs in ([("sgl", str(two), None)], [("sgl", str(pr), None), ("ts", str(px), str(pp) + ".2")]):
            if specs[-1][2]:
                Path(specs[-1][2]).write_text(json.dumps({"a": pres["profile"], "b": pres["profile"]}))
            try:
                e2e.gap_table(specs)
            except ValueError as err:
                assert "runs" in str(err) or "windows" in str(err)
            else:
                raise AssertionError(f"no refusal for {specs}")


def test_gap_table_decode_rounds_are_decode_lines_times_the_interval() -> None:
    """TokenSpeed's batch logger counts every round and writes a Decode line on a count that is a multiple of the
    interval only when that round is decode-only, so Decode lines x interval estimates the decode-only rounds with the
    Prefill/Mix rounds already left out. On a synthetic two-rank log with known rounds (half of them Prefill, as at
    C=384) gap_parts gives each rank's Prefill rounds exactly and its decode-only rounds within 5 %; the former
    lines x interval - Prefill rounds took the Prefill rounds out twice. At interval 1 the count is exact."""
    e2e = load("e2e_decompose.py")
    T = 1_800_000_000.0
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "server.log"
        for interval in (40, 1):
            lines, truth = lockstep_engine_log(T, rounds=16000 if interval > 1 else 2000, interval=interval,
                                               p_prefill=0.5, jitter=0.0)
            log.write_text("".join(lines))
            end = max(e["ts"] for e in e2e.parse_lines(lines)) + 1
            g = e2e.gap_parts(e2e.decompose(str(log), window=(T - 1, end), decode_log_interval=interval))
            for r, t in truth.items():
                x = g["ranks"][str(r)]
                assert x["prefill_rounds"] == t["rounds_prefill"], (x["prefill_rounds"], t)
                if interval == 1:
                    assert x["decode_rounds"] == t["rounds_decode_only"] and x["decode_rounds_source"].startswith("exact")
                    continue
                assert abs(x["decode_rounds"] / t["rounds_decode_only"] - 1) < 0.05, (x["decode_rounds"], t)
                assert x["decode_rounds"] - x["prefill_rounds"] < 0.2 * t["rounds_decode_only"]  # the former formula
                assert x["decode_rounds_source"].startswith("approximate: decode-only rounds = Decode lines x 40")
                assert x["decode_round_ms"] == 1e3 * x["decode_time_s"] / x["decode_rounds"]
                # the unlogged rounds' time is unattributed: decode_round_ms is the lower bound, this the upper
                assert x["decode_round_ms_upper"] == (1e3 * (x["decode_time_s"] + x["unattributed_s"])
                                                      / x["decode_rounds"])
            assert g["all"]["decode_rounds"] == sum(x["decode_rounds"] for x in g["ranks"].values())
            assert (g["all"]["decode_round_ms_upper"] is None) == (interval == 1)


def test_gap_table_rate_parts_and_their_excess_per_serving_hour() -> None:
    """The rate parts every engine gives (all rounds per rank per second, mean round, tokens per round, round per
    running request, prefill and generation tokens per second per rank), X / REF, and each one's excess in seconds per
    serving hour, ranked: 3600 x (1 - X / REF), for a time 3600 x (1 - REF / X). vLLM's rounds are its step records and
    its generation tokens Prometheus'; TokenSpeed's rounds are Prefill/Mix + decode-only rounds and its generation
    tokens come from --gap-generation (the aggregate's server total), missing without it."""
    e2e = load("e2e_decompose.py")

    def vrank(steps, ptok, dtok, running):
        return {"prefill_tokens": ptok, "prefix_cached_share": 0.95, "decode_tokens": dtok, "step_records": steps,
                "mean_step_record_s": 100.0 / steps, "running_avg": running, "max_running": 2 * running,
                "acceptance_length": 3.5, "kv_cache_usage": {"p50": 0.5, "max": 0.6}}

    ref = {"engine": "vllm", "label": "v", "server_span_s": 100.0,
           "ranks": {"0": vrank(1000, 400000.0, 50000.0, 100.0), "1": vrank(1000, 600000.0, 50000.0, 100.0)}}
    rank = {"prefill_time_s": 60.0, "decode_time_s": 20.0, "idle_s": 0.0, "unattributed_s": 20.0, "peer_wait_s": 0.0,
            "interval_fit_residual_s": 0.0, "prefill_chunks": 200, "prefill_tokens": 400000, "decode_lines": 5,
            "decode_tokens_logged": 10000.0, "avg_accept_len_line_mean": 3.5}
    x = {"engine": "tokenspeed", "label": "t", "server_span_s": 100.0, "decode_log_interval": 40,
         "ranks": {"0": dict(rank), "1": dict(rank)}}
    pres = {"w": {"ranks": {"0": {"running": {"median": 80, "max": 90}}, "1": {"running": {"median": 120, "max": 130}}},
                  "all": {"cached_share": 0.95}}}
    agg = {"server_metrics": {"tokens": {"generation_total": 60000}}}
    with tempfile.TemporaryDirectory() as d:
        pr, px, pp, pa = (Path(d) / n for n in ("v.json", "t.json", "p.json", "agg.json"))
        pr.write_text(json.dumps([ref])); px.write_text(json.dumps([x])); pp.write_text(json.dumps(pres))
        pa.write_text(json.dumps(agg))
        res = e2e.gap_table([("vllm", str(pr), None), ("ts", str(px), str(pp))], {"ts": 60000.0})
        bare = e2e.gap_table([("vllm", str(pr), None), ("ts", str(px), str(pp))])
        out = subprocess.run([sys.executable, str(HERE / "e2e_decompose.py"), "--gap-table", f"vllm={pr}",
                              "--gap-table", f"ts={px},{pp}", "--gap-generation", f"ts={pa}"],
                             capture_output=True, text=True, check=True).stdout
        try:
            e2e.gap_table([("vllm", str(pr), None)], {"nope": 1.0})
        except ValueError as err:
            assert "nope" in str(err)
        else:
            raise AssertionError("an unknown --gap-generation label was not refused")
    v, t = res["sides"][0]["all"], res["sides"][1]["all"]
    # vLLM: 2000 step records over 2 ranks x 100 s; 1.1M tokens over them; generation from Prometheus
    assert v["rounds_total"] == 2000 and v["rounds_per_s_per_rank"] == 10.0 and v["mean_round_ms"] == 100.0
    assert v["generation_tokens"] == 100000.0 and v["generation_tokens_source"] == e2e.GENERATION_SOURCES["vllm"]
    assert v["tokens_per_round"] == 1100000.0 / 2000 and v["round_ms_per_running"] == 1.0
    assert v["prefill_tokens_per_s_per_rank"] == 5000.0 and v["generation_tokens_per_s_per_rank"] == 500.0
    # TokenSpeed: 2 x 200 Prefill/Mix + 2 x 5 x 40 decode-only rounds = 800; running median (80 + 120) / 2 = 100
    assert t["rounds_total"] == 800 and t["rounds_per_s_per_rank"] == 4.0 and t["mean_round_ms"] == 250.0
    assert t["generation_tokens"] == 60000.0 and t["generation_tokens_source"] == e2e.GENERATION_SOURCES["given"]
    assert t["tokens_per_round"] == (800000 + 60000) / 800 and t["round_ms_per_running"] == 2.5
    assert bare["sides"][1]["all"]["generation_tokens"] is None and bare["sides"][1]["all"]["tokens_per_round"] is None
    ex = {r["part"]: r for r in res["rate_excess"][0]["parts"]}
    assert abs(ex["rounds_per_s_per_rank"]["excess_s_per_hour"] - 3600 * 0.6) < 1e-9
    assert abs(ex["mean_round_ms"]["excess_s_per_hour"] - 3600 * (1 - 100 / 250)) < 1e-9
    assert abs(ex["round_ms_per_running"]["excess_s_per_hour"] - 3600 * (1 - 1 / 2.5)) < 1e-9
    assert abs(ex["prefill_tokens_per_s_per_rank"]["excess_s_per_hour"] - 3600 * (1 - 4000 / 5000)) < 1e-9
    assert abs(ex["generation_tokens_per_s_per_rank"]["excess_s_per_hour"] - 3600 * (1 - 300 / 500)) < 1e-9
    assert ex["tokens_per_round"]["excess_s_per_hour"] < 0  # TokenSpeed carries more tokens per round
    order = [r["excess_s_per_hour"] for r in res["rate_excess"][0]["parts"]]
    assert order == sorted(order, reverse=True)
    assert "| 3 | round_ms_per_running | 2.5 | 1 | 2.500 | +2160.0 |" in out, out
    row = {r["part"]: r for r in res["rows"]}
    assert row["mean_round_ms"]["values"] == [100.0, 250.0] and row["generation_tokens"]["ratio_to_ref"] == [0.6]


def _accept_bench(path, rows):
    """benchmark.json with one result per (phase, tok/s, TTFT ms, TPOT ms, EvalScope Avg Decoded Tok/Iter), O = 101."""
    results = [{"phase": ph, "concurrency": 1, "summary": {
        "Avg Output Tokens": 101.0, "Output Throughput (tok/s)": tps, "Avg TTFT (ms)": ttft,
        "Avg TPOT (ms)": tpot, "Avg Latency (s)": (ttft + 100 * tpot) / 1e3, "Avg Decoded Tok/Iter": acc}}
        for ph, tps, ttft, tpot, acc in rows]
    path.write_text(json.dumps({"results": results}))


def _accept_decomp(path, labels_gap):
    runs = [{"label": lab, "ranks": {"0": {"prefill_time_s": 1.0, "decode_time_s": 1.0, "prefill_chunks": 1,
                                           "chunk_time_s": {"median": 0.1},
                                           "full_batch_line_gap_s": {"median": gap},
                                           "prefill_to_decode_gap_s": {"max": 0.0}}}}
            for lab, gap in labels_gap]
    path.write_text(json.dumps(runs))


def _accept_requests(path, rows):
    """Per-request EvalScope records (phase, request id, acc_len) and the server's Accept_num_tokens_avg Finish lines
    (rid, value)."""
    path.with_suffix(".req").write_text("".join(json.dumps({"phase": ph, "concurrency": 1, "request_id": rid,
                                                             "acc_len": acc}) + "\n" for ph, rid, acc, _ in rows))
    path.with_suffix(".log").write_text("".join(finish_acc(1.8e9, rid, srv) for _, rid, _, srv in rows if srv is not None))


def test_accept_split_parts_sum_to_the_gap() -> None:
    e2e = load("e2e_decompose.py")
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        # REF: step 10 ms, A 5 -> 2 ms/token; X: step 12 ms, A 4 -> 3 ms/token, plus 0.1 ms/token other
        _accept_bench(d / "ref.json", [("measured-1", 300.0, 700.0, 2.0, 5.0), ("measured-2", 300.0, 700.0, 2.0, 5.0)])
        _accept_bench(d / "x.json", [("measured-1", 200.0, 800.0, 3.1, 4.0), ("measured-2", 250.0, 800.0, 2.4, 5.0)])
        _accept_decomp(d / "ref-d.json", [("measured-1", 0.4), ("measured-2", 0.4)])  # 0.4 s / 40 rounds = 10 ms
        _accept_decomp(d / "x-d.json", [("measured-1", 0.48), ("measured-2", 0.48)])
        _accept_requests(d / "ref", [("measured-1", "q1", 5.1, 5.0), ("measured-2", "q2", 5.0, 5.0)])
        _accept_requests(d / "x", [("measured-1", "r1", 4.2, 4.0), ("measured-2", "r2", 5.0, 5.0)])
        res = e2e.accept_split([("REF", str(d / "ref.json")), ("X", str(d / "x.json"))],
                               {"REF": str(d / "ref-d.json"), "X": str(d / "x-d.json")}, 40,
                               {k: [str(d / f"{k.lower()}.log")] for k in ("REF", "X")},
                               {k: [str(d / f"{k.lower()}.req")] for k in ("REF", "X")})
    p1 = next(p for p in res["pairs"] if p["phase"] == "measured-1")
    assert p1["acceptance_source"] == "server" and "split_incomplete" not in p1
    assert abs(p1["ttft_part_ms"] - 100.0) < 1e-9
    assert abs(p1["step_part_ms"] - 100 * 2 / 5) < 1e-9          # D (s_X - s_R) / A_R = 40 ms
    assert abs(p1["accept_part_ms"] - 100 * 12 * (1 / 4 - 1 / 5)) < 1e-9  # 60 ms
    assert abs(p1["other_part_ms"] - 100 * 0.1) < 1e-9
    parts = sum(p1[k] for k in ("ttft_part_ms", "step_part_ms", "accept_part_ms", "other_part_ms"))
    assert abs(parts - p1["latency_gap_ms"]) < 1e-9
    assert abs(p1["log_accept"] + p1["log_step"] - (math.log(4 / 5) - math.log(1.2))) < 1e-12
    x1 = next(p for p in res["points"] if p["label"] == "X" and p["phase"] == "measured-1")
    assert x1["acceptance_source"] == "server" and x1["acceptance"] == 4.0
    assert abs(x1["acceptance_evalscope_vs_server_max_abs_diff"] - 0.2) < 1e-9
    row = res["summary"][0]
    assert row["repetitions"] == 2 and row["split_incomplete"] == 0 and row["accept_part_ms"]["min"] == 0.0
    assert "acceptance share" in e2e.accept_split_markdown(res)
    ps = {r["label"]: r for r in res["point_summary"]}
    assert set(ps) == {"REF", "X"} and all(r["tok_per_s"]["n"] == r["repetitions"] for r in ps.values())
    assert "| step/A ms |" in e2e.accept_split_markdown(res)


def test_accept_split_uses_the_harmonic_mean_of_per_request_acceptance() -> None:
    """Decode time follows mean(1/A_i): REF requests at A = 3, 3 and X requests at A = 2, 4 have the same
    arithmetic mean 3, but X's TPOT = s x mean(1/A_i) = 20 x 0.375 = 7.5 ms against REF's 20 / 3 ms. With
    D = 499 and the same 20 ms step, X decodes 499 x 20 x (0.375 - 1/3) = 415.8 ms longer, all of it acceptance."""
    e2e = load("e2e_decompose.py")
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        for name, tpot, accs in (("ref", 20 / 3, (3.0, 3.0)), ("x", 7.5, (2.0, 4.0))):
            res = {"phase": "measured-1", "concurrency": 1, "summary": {
                "Avg Output Tokens": 500.0, "Output Throughput (tok/s)": 100.0, "Avg TTFT (ms)": 50.0,
                "Avg TPOT (ms)": tpot, "Avg Latency (s)": (50 + 499 * tpot) / 1e3, "Avg Decoded Tok/Iter": 3.0}}
            (d / f"{name}.json").write_text(json.dumps({"results": [res]}))
            _accept_decomp(d / f"{name}-d.json", [("measured-1", 0.8)])  # 0.8 s / 40 rounds = 20 ms
            _accept_requests(d / name, [("measured-1", f"{name}{i}", a, a) for i, a in enumerate(accs)])
        res = e2e.accept_split([("REF", str(d / "ref.json")), ("X", str(d / "x.json"))],
                               {"REF": str(d / "ref-d.json"), "X": str(d / "x-d.json")}, 40,
                               {k: [str(d / f"{k.lower()}.log")] for k in ("REF", "X")},
                               {k: [str(d / f"{k.lower()}.req")] for k in ("REF", "X")})
    p = res["pairs"][0]
    assert abs(p["latency_gap_ms"] - 499 * (7.5 - 20 / 3)) < 1e-9
    assert abs(p["accept_part_ms"] - 499 * 20 * (0.375 - 1 / 3)) < 1e-9 and abs(p["accept_part_ms"] - 415.83) < 0.01
    assert abs(p["step_part_ms"]) < 1e-9 and abs(p["other_part_ms"]) < 1e-9 and p["ttft_part_ms"] == 0
    assert {x["label"]: x["acceptance"] for x in res["points"]} == {"REF": 3.0, "X": 8 / 3}


def test_accept_split_pair_needs_one_acceptance_source() -> None:
    """REF's requests all match server lines, X's do not: the pair has no acceptance split (the server counts
    verify steps, EvalScope stream chunks), and the summary counts it as incomplete."""
    e2e = load("e2e_decompose.py")
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        _accept_bench(d / "ref.json", [("measured-1", 300.0, 700.0, 2.0, 5.0)])
        _accept_bench(d / "x.json", [("measured-1", 200.0, 800.0, 3.1, 4.0)])
        _accept_decomp(d / "ref-d.json", [("measured-1", 0.4)])
        _accept_decomp(d / "x-d.json", [("measured-1", 0.48)])
        _accept_requests(d / "ref", [("measured-1", "q1", 5.0, 5.0)])
        _accept_requests(d / "x", [("measured-1", "r1", 4.0, None)])
        res = e2e.accept_split([("REF", str(d / "ref.json")), ("X", str(d / "x.json"))],
                               {"REF": str(d / "ref-d.json"), "X": str(d / "x-d.json")}, 40,
                               {k: [str(d / f"{k.lower()}.log")] for k in ("REF", "X")},
                               {k: [str(d / f"{k.lower()}.req")] for k in ("REF", "X")})
        without = e2e.accept_split([("REF", str(d / "ref.json")), ("X", str(d / "x.json"))],
                                   {"REF": str(d / "ref-d.json"), "X": str(d / "x-d.json")}, 40)
    p = res["pairs"][0]
    assert p["split_incomplete"] == "acceptance sources differ: evalscope requests vs server"
    assert "accept_part_ms" not in p and res["summary"][0]["split_incomplete"] == 1
    assert res["summary"][0]["accept_part_ms"] is None and abs(p["ttft_part_ms"] - 100) < 1e-9
    # without per-request values the EvalScope summary (an arithmetic mean) is not used for the split
    assert without["pairs"][0]["split_incomplete"].startswith("no per-request acceptance")



def _pctl(values, p):
    """InferenceX's linear-interpolation percentile (infx/results/agentic/common.py), p in 0-100."""
    v = sorted(values); k = (len(v) - 1) * p / 100; f = int(k)
    return v[f] if f + 1 >= len(v) else v[f] + (k - f) * (v[f + 1] - v[f])


def _export(path, rows):
    """profile_export.jsonl rows (phase, start_s, ttft_ms, end_s, isl, osl, itl_ms, agent_depth, error)."""
    out = []
    for phase, start, ttft, end, isl, osl, itl, depth, err in rows:
        rec = {"metadata": {"benchmark_phase": phase, "request_start_ns": int(start * 1e9),
                            "request_end_ns": int(end * 1e9), "agent_depth": depth},
               "metrics": {"time_to_first_token": {"value": ttft}, "input_sequence_length": {"value": isl},
                           "output_sequence_length": {"value": osl},
                           "full_response_inter_token_latency": {"value": itl}}}
        if err:
            rec["error"] = {"type": "x"}
        out.append(json.dumps(rec) + "\n")
    Path(path).write_text("".join(out))


def test_predict_intvty_binned_flat_and_overlap_terms() -> None:
    """--predict-intvty: ITL_i = s_i ceil((OSL_i - 1) / A) / (OSL_i - 1); s_i the batch-1 step of
    the request's context bucket (bins with >= 3 gaps, else clean_all), with the overlap term
    (1 - f_i) s_bs1 + f_i s_bs2; interactivity = 1 / InferenceX percentile; decode tokens by context."""
    e2e = load("e2e_decompose.py")
    st = {"log": "x", "ranks": {"0": {
        "clean_all": {"accept_len_mean": 3.5, "step_ms_median": 10.0},
        "clean_steps": {"bs1/256k-512k": {"n": 5, "step_ms_median": 10.5},
                        "bs1/0k-32k": {"n": 2, "step_ms_median": 9.0},     # n < 3: clean_all instead
                        "bs2/256k-512k": {"n": 4, "step_ms_median": 12.0}}}}}
    with tempfile.TemporaryDirectory() as d:
        pe = Path(d) / "profile_export.jsonl"
        _export(pe, [("warmup", -5, 0, 1.1, 1000, 50, 9.0, 0, False),        # overlaps r1's decode by 1.0 s
                     ("profiling", 0, 100, 10, 300000, 701, 3.1, 0, False),   # r1: 256k-512k, 200 rounds
                     ("profiling", 2, 0, 3, 5000, 100, 9.9, 0, True),         # errored: neither request nor overlap
                     ("profiling", 5, 0, 7.5, 10000, 351, 3.3, 1, False),     # r2: subagent inside r1, 100 rounds
                     ("profiling", 20, 0, 21, 10000, 1, 1.0, 0, False)])      # OSL 1: no ITL
        x = e2e.predict_intvty(st, str(pe))
    r1, r2 = 10.5e-3 * 200 / 700, 10.0e-3 * 100 / 350
    f1 = (1.0 + 2.5) / 9.9
    o1 = ((1 - f1) * 10.5e-3 + f1 * 12.0e-3) * 200 / 700
    o2 = 12.0e-3 * 100 / 350  # f = 1, no bs2 bin of 0k-32k: the median of the bs2 bins
    assert (x["n_requests"], x["accept_len"], x["step_bs2_ms"]) == (2, 3.5, 12.0)
    assert math.isclose(x["pred_median"], 1 / _pctl([r1, r2], 50)) and math.isclose(x["pred_p90"], 1 / _pctl([r1, r2], 90))
    flat = [10e-3 * 200 / 700, 10e-3 * 100 / 350]
    assert math.isclose(x["pred_flat_p90"], 1 / _pctl(flat, 90))
    assert math.isclose(x["pred_overlap_median"], 1 / _pctl([o1, o2], 50))
    assert math.isclose(x["pred_overlap_p90"], 1 / _pctl([o1, o2], 90))
    assert math.isclose(x["export_p90"], 1 / _pctl([3.1e-3, 3.3e-3], 90))
    assert math.isclose(x["a_over_step"], 350.0)
    assert x["by_agent_depth"]["1"]["n"] == 1 and x["by_agent_depth"]["1"]["mean_overlap"] == 1.0
    assert math.isclose(x["by_agent_depth"]["0"]["mean_overlap"], f1)
    assert {k: v["tokens"] for k, v in x["decode_tokens_by_context"].items()} == {"0k-32k": 351, "256k-512k": 701}
    md = e2e.predict_intvty_markdown([("p", x)]).splitlines()
    assert md[2].startswith("| p | 3.500 | 10.00 | 12.00 | 350.0 |"), md[2]
    assert "| 256k-512k | 66.6% |" in md


def test_predict_intvty_cli_and_existing_output_unchanged() -> None:
    """--predict-intvty on the AgentX C=1 fixture adds its section after the step table and intvty_prediction to
    the JSON; without it the stdout and JSON carry neither."""
    with tempfile.TemporaryDirectory() as d:
        write_agentic_c1(d)
        log, pe = Path(d) / "server.log", Path(d) / "profile_export.jsonl"
        base = [sys.executable, str(HERE / "e2e_decompose.py"), "--log", str(log), "--window-from-aiperf", str(pe),
                "--step-table", "--decode-log-interval", "40"]
        plain = subprocess.run(base + ["--out-json", str(Path(d) / "a.json")], capture_output=True, text=True, check=True)
        pred = subprocess.run(base + ["--out-json", str(Path(d) / "b.json"), "--predict-intvty"],
                              capture_output=True, text=True, check=True)
        assert pred.stdout.startswith(plain.stdout)
        assert "intvty" not in plain.stdout and "intvty_prediction" not in json.loads((Path(d) / "a.json").read_text())[0]
        extra = pred.stdout[len(plain.stdout):].splitlines()
        assert extra[0] == "== interactivity prediction (--predict-intvty)"
        x = json.loads((Path(d) / "b.json").read_text())[0]["intvty_prediction"]
        assert x["accept_len"] == 3.5 and math.isclose(x["step_ms"], 10.66, abs_tol=1e-3)
        bad = subprocess.run([sys.executable, str(HERE / "e2e_decompose.py"), "--log", str(log), "--predict-intvty",
                              "--out-json", str(Path(d) / "c.json")], capture_output=True, text=True)
        assert bad.returncode == 2 and "--predict-intvty needs --step-table" in bad.stderr


def _flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flat(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def test_decode_log_interval_keeps_hidden_decode_out_of_prefill() -> None:
    """With --decode-log-interval > 1 a Prefill -> Prefill gap's excess over the chunk median is unattributed, not
    prefill; with 1 (or not given) the whole gap stays prefill, and only the new fields differ."""
    e2e = load("e2e_decompose.py")
    T = 1_800_000_000.0
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "server.log"
        log.write_text("".join(hidden_decode_log(T)))
        base, one, forty = (e2e.decompose(str(log), 8192, decode_log_interval=n) for n in (None, 1, 40))
        x0, x1, x40 = (r["ranks"]["0"] for r in (base, one, forty))
        assert abs(x0["prefill_time_s"] - (0.3 + 0.6 + 0.2 + 0.1)) < 1e-4  # tail chunk at c_med
        assert x0["prefill_gap_excess"] is None and x0["unattributed_s"] == 0.0
        assert base["warnings"] and "not given" in base["warnings"][0] and not one["warnings"]
        new = {"decode_log_interval", "prefill_gap_rule", "warnings"}
        assert {k: v for k, v in base.items() if k not in new} == {k: v for k, v in one.items() if k not in new}
        assert abs(x40["prefill_time_s"] - (x0["prefill_time_s"] - 0.5)) < 1e-4
        assert abs(x40["unattributed_s"] - 0.5) < 1e-4 and x40["prefill_gap_excess"]["n_gaps"] >= 1  # + timestamp noise
        assert x40["prefill_gap_excess"]["hidden_decode_s"] == 0.0
        assert "> 1" in forty["warnings"][0] and "server started with --decode-log-interval 1" in forty["warnings"][0]
        assert "RECIPE_" not in forty["warnings"][0]
        # the fields this rule changes on this fixture; every other existing field keeps its value
        f0, f40 = _flat({k: v for k, v in base.items() if k not in new}), _flat({k: v for k, v in forty.items() if k not in new})
        changed = {k for k in f0 if f0[k] != f40.get(k) and not (isinstance(f0[k], float) and abs(f0[k] - f40[k]) < 1e-9)}
        assert changed == {"ranks.0.prefill_time_s", "ranks.0.prefill_overhead_vs_chunk_model_s",
                           "ranks.0.prefill_tok_per_s_while_prefilling", "ranks.0.unattributed_s",
                           "ranks.0.fractions.prefill", "ranks.0.fractions.unattributed",
                           "sum.max_rank_prefill_plus_decode_s", "sum.mean_prefill_time_s",
                           "sum.max_rank_prefill_plus_decode_plus_between_wave_idle_s"}, changed
        assert abs(x40["idle_s"] - x0["idle_s"]) < 1e-9 and x40["decode_time_s"] == x0["decode_time_s"]
        span = x40["span_s"]
        assert abs(x40["prefill_time_s"] + x40["decode_time_s"] + x40["idle_s"] + x40["unattributed_s"] - span) < 1e-9


def test_decode_log_interval_finish_in_gap_is_hidden_decode() -> None:
    """Single-rank window mode: a Finish line inside the long Prefill -> Prefill gap proves a decode round ran
    there, so the excess is hidden decode (decode time), not unattributed."""
    e2e = load("e2e_decompose.py")
    T = 1_800_000_000.0
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "server.log"
        log.write_text("".join(hidden_decode_log(T, finish_in_gap=True)))
        win = (T, T + 2.4)
        x0 = e2e.decompose(str(log), window=win)["ranks"]["0"]
        x40 = e2e.decompose(str(log), window=win, decode_log_interval=40)["ranks"]["0"]
        g = x40["prefill_gap_excess"]
        assert g["n_hidden_decode_gaps"] == 1 and abs(g["hidden_decode_s"] - 0.5) < 1e-4
        assert x40["unattributed_s"] < 1e-5  # timestamp noise only
        assert abs(x40["decode_time_s"] - (x0["decode_time_s"] + 0.5)) < 1e-4
        assert abs(x40["prefill_time_s"] - (x0["prefill_time_s"] - 0.5)) < 1e-4


def test_cli_warns_on_decode_log_interval_above_one() -> None:
    T = 1_800_000_000.0
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "server.log"
        log.write_text("".join(hidden_decode_log(T)))
        cmd = [sys.executable, str(HERE / "e2e_decompose.py"), "--log", str(log), "--prompt-tokens", "8192",
               "--out-json", str(Path(d) / "o.json")]
        p = subprocess.run(cmd + ["--decode-log-interval", "40"], capture_output=True, text=True, check=True)
        assert "WARNING" in p.stderr and "unattributed=0.50s" in p.stdout
        assert json.loads((Path(d) / "o.json").read_text())[0]["ranks"]["0"]["unattributed_s"] > 0.49
        p = subprocess.run(cmd + ["--decode-log-interval", "1"], capture_output=True, text=True, check=True)
        assert "WARNING" not in p.stderr and "unattributed=" not in p.stdout


def test_decode_log_interval_uses_a_valid_interval_fit_for_peer_wait_and_decode() -> None:
    """Two attention-DP ranks at decode log interval 40: batch_log.py interval-fit is valid, so inside its kept
    intervals prefill, decode and peer_wait_s are the fit's and unattributed_s is the line rule's outside them; the
    split still sums to the span and peer-wait matches the generator's share. Written with interval 1, the log gives
    the same fields at --decode-log-interval 1 as without the flag, with no fit."""
    e2e = load("e2e_decompose.py")
    T = 1_800_000_000.0
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "server.log"
        lines, truth = lockstep_engine_log(T, rounds=8000, interval=40)
        log.write_text("".join(lines))
        end = max(e["ts"] for e in e2e.parse_lines(lines))
        r = e2e.decompose(str(log), window=(T, end), decode_log_interval=40)
        assert r["interval_fit"]["valid"] and "interval fit valid" in r["warnings"][-1]
        for k, x in r["ranks"].items():
            f = x["interval_fit"]
            assert x["unattributed_s"] < 0.25 * f["line_rule"]["unattributed_s"]
            assert abs(x["peer_wait_s"] / f["covered_s"] - truth[int(k)]["peer_wait_s"] / truth[int(k)]["span_s"]) < 0.01
            assert abs(x["prefill_time_s"] - (f["line_rule"]["prefill_time_s"] - f["line_rule_covered"]["prefill_s"]
                                              + f["own_prefill_s"])) < 1e-9
            total = (x["prefill_time_s"] + x["decode_time_s"] + x["peer_wait_s"] + x["unattributed_s"] + x["idle_s"]
                     + x["interval_fit_residual_s"])
            assert abs(total - x["span_s"]) < 1e-6
            assert abs(sum(x["fractions"].values()) - 1) < 1e-9
        # the single-rank fixture: not valid, nothing replaced
        one = Path(d) / "one.log"
        one.write_text("".join(hidden_decode_log(T)))
        r1 = e2e.decompose(str(one), 8192, decode_log_interval=40)
        assert not r1["interval_fit"]["valid"] and r1["ranks"]["0"]["interval_fit"] is None
        assert r1["ranks"]["0"]["peer_wait_s"] == 0.0 and "not valid" in r1["warnings"][-1]
        lines1, _ = lockstep_engine_log(T, rounds=4000, interval=1)
        log.write_text("".join(lines1))
        end = max(e["ts"] for e in e2e.parse_lines(lines1))
        base, n1 = (e2e.decompose(str(log), window=(T, end), decode_log_interval=n) for n in (None, 1))
        new = {"decode_log_interval", "prefill_gap_rule", "warnings"}
        assert n1["interval_fit"] is None
        assert {k: v for k, v in base.items() if k not in new} == {k: v for k, v in n1.items() if k not in new}


def test_predict_intvty_rank_without_clean_decode_step_exits_with_reason() -> None:
    """A rank whose clean_all has no step (only Prefill lines, as on an attention-DP rank that served no decode in
    the window) ends --predict-intvty with its reason, not a TypeError; the decoding rank still predicts."""
    e2e = load("e2e_decompose.py")
    T = 1_800_000_000.0
    lines = [batch(T, "Prefill", 0, new_seq=1, new_token=4000, running_req=1),
             batch(T + 0.5, "Prefill", 0, new_seq=1, new_token=4000, running_req=2)]
    lines += [batch(T + 1.0 + 0.01 * i, "Decode", 1, running_req=1, acc=3.0, seq=5000) for i in range(6)]
    with tempfile.TemporaryDirectory() as d:
        log, pe = Path(d) / "server.log", Path(d) / "profile_export.jsonl"
        log.write_text("".join(lines))
        _export(pe, [("profiling", T + 0.9, 5, T + 1.06, 5000, 16, 3.3, 0, False)])
        st = e2e.step_table(str(log), 1)
        assert st["ranks"]["0"]["clean_all"]["step_ms_median"] is None and st["ranks"]["1"]["clean_all"]["n"] == 4
        try:
            e2e.predict_intvty(st, str(pe))
            raise AssertionError("predict_intvty returned for a rank without a clean decode step")
        except SystemExit as e:
            assert "rank 0 has no clean decode step or acceptance for --predict-intvty" in str(e)
        x = e2e.predict_intvty(st, str(pe), rank=1)
        assert x["accept_len"] == 3.0 and math.isclose(x["step_ms"], 10.0, rel_tol=1e-6)
        cli = subprocess.run([sys.executable, str(HERE / "e2e_decompose.py"), "--log", str(log), "--step-table",
                              "--decode-log-interval", "1", "--predict-intvty", "--intvty-export", str(pe),
                              "--out-json", str(Path(d) / "x.json")], capture_output=True, text=True)
        assert cli.returncode == 1 and "TypeError" not in cli.stderr
        assert "rank 0 has no clean decode step or acceptance for --predict-intvty" in cli.stderr


def test_a_reference_engines_log_read_as_tokenspeed_is_named_not_a_traceback() -> None:
    e2e = load("e2e_decompose.py")
    fx = HERE / "fixtures" / "engine-logs"
    cases = {"sglang-dp2tp2-batch-lines.log": "it looks like an SGLang log", "vllm-dp2-stats-lines.log": "it looks like a vLLM log"}
    with tempfile.TemporaryDirectory() as d:
        for log, said in cases.items():
            cli = subprocess.run([sys.executable, str(HERE / "e2e_decompose.py"), "--engine", "tokenspeed", "--log",
                                  str(fx / log), "--out-json", str(Path(d) / "x.json")], capture_output=True, text=True)
            assert cli.returncode == 1 and "Traceback" not in cli.stderr, cli.stderr
            assert cli.stderr.count("\n") == 1 and said in cli.stderr, cli.stderr
            assert cli.stderr.startswith(f"e2e_decompose.py: --engine tokenspeed: {fx / log} has no TokenSpeed batch line")
        # vLLM stamps carry no year: a 02-29 stamp is a vLLM line in a leap year (the window's) and in any other year
        leap = Path(d) / "vllm-02-29.log"
        leap.write_text((fx / "vllm-dp2-stats-lines.log").read_text().replace("m12-03 ", "m02-29 "))
        assert leap.read_text().count("m02-29 ") == 7
        assert [e2e.log_engine(str(leap), y) for y in (2028, 2027, None)] == ["vllm"] * 3
        cli = subprocess.run([sys.executable, str(HERE / "e2e_decompose.py"), "--engine", "tokenspeed", "--log",
                              str(leap), "--log-year", "2027", "--out-json", str(Path(d) / "x.json")],
                             capture_output=True, text=True)
        assert cli.returncode == 1 and "Traceback" not in cli.stderr and "it looks like a vLLM log" in cli.stderr, cli.stderr


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("ok")


def test_explicit_window_equals_the_aiperf_window_it_names() -> None:
    """--window START,END over the AIPerf profile's own window gives --window-from-aiperf's decomposition and step
    table (stdout equal, JSON equal but for window_given); a narrower window cuts lines; malformed or crossed
    windows and both flags together are refused."""
    import datetime as dt
    e2e = load("e2e_decompose.py")
    iso = lambda t: dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")  # noqa: E731
    with tempfile.TemporaryDirectory() as d:
        write_agentic_c1(d)
        log, pe = Path(d) / "server.log", Path(d) / "profile_export.jsonl"
        t0, t1 = e2e.aiperf_window(str(pe))
        cmd = [sys.executable, str(HERE / "e2e_decompose.py"), "--log", str(log), "--step-table",
               "--decode-log-interval", "40"]
        ref = subprocess.run(cmd + ["--window-from-aiperf", str(pe), "--out-json", str(Path(d) / "a.json")],
                             capture_output=True, text=True, check=True)
        # naive times are UTC; an explicit offset is honoured
        for spec in (f"{iso(t0)},{iso(t1)}", f"{iso(t0)}Z,{iso(t1)}Z",
                     dt.datetime.fromtimestamp(t0, dt.timezone(dt.timedelta(hours=-5))).isoformat() + "," + iso(t1)):
            got = subprocess.run(cmd + ["--window", spec, "--out-json", str(Path(d) / "b.json")],
                                 capture_output=True, text=True, check=True)
            assert got.stdout == ref.stdout
            a, b = json.loads((Path(d) / "a.json").read_text()), json.loads((Path(d) / "b.json").read_text())
            given = b[0].pop("window_given")
            fa, fb = _flat(a[0]), _flat(b[0])  # the ISO times are whole microseconds, AIPerf's nanoseconds
            assert fa.keys() == fb.keys()
            near = lambda x, y: x == y or (isinstance(x, float) and math.isclose(x, y, abs_tol=1e-5)) or (  # noqa: E731
                isinstance(x, list) and len(x) == len(y) and all(near(u, v) for u, v in zip(x, y)))
            assert all(near(fa[k], fb[k]) for k in fa), [k for k in fa if not near(fa[k], fb[k])]
            assert given["source"] == "--window" and math.isclose(given["start"], t0, abs_tol=1e-6)
            assert math.isclose(given["span_s"], t1 - t0, abs_tol=1e-5)
        half = subprocess.run(cmd + ["--window", f"{iso(t0)},{iso((t0 + t1) / 2)}", "--out-json",
                                     str(Path(d) / "c.json")], capture_output=True, text=True, check=True)
        c = json.loads((Path(d) / "c.json").read_text())[0]
        assert math.isclose(c["server_span_s"], (t1 - t0) / 2, abs_tol=1e-5) and half.stdout != ref.stdout
        for bad, msg in (([f"{iso(t1)},{iso(t0)}"], "START before END"), (["2027-01-15T08:00:00"], "expected START,END"),
                         (["x,y"], "expected START,END")):
            p = subprocess.run(cmd + ["--window", bad[0], "--out-json", str(Path(d) / "d.json")],
                               capture_output=True, text=True)
            assert p.returncode == 2 and msg in p.stderr, p.stderr
        both = subprocess.run(cmd + ["--window", f"{iso(t0)},{iso(t1)}", "--window-from-aiperf", str(pe),
                                     "--out-json", str(Path(d) / "e.json")], capture_output=True, text=True)
        assert both.returncode == 2 and "not both" in both.stderr


def _step_run(label, clean, mix, full, interval=1):
    """A one-run decomposition holding only a step_table: clean {rank: {bin: (ms, n)}}, mix likewise (dN/ctx bins),
    full {rank: (budget, ms, n)}."""
    ranks = {}
    for r in sorted(set(clean) | set(mix) | set(full)):
        budget, fms, fn = full.get(r, (8192, None, 0))
        ranks[r] = {"clean_steps": {b: {"n": n, "step_ms_median": ms} for b, (ms, n) in clean.get(r, {}).items()},
                    "mix_rounds": {"budget_tokens": budget, "upper_bound": interval > 1,
                                   "bins": {b: {"n": n, "round_ms_median": ms} for b, (ms, n) in mix.get(r, {}).items()},
                                   "full_budget": {"n": fn, "round_ms_median": fms} if fn else {"n": 0}}}
    return [{"label": label, "decode_log_interval": interval, "step_table": {"window": [0, 1], "ranks": ranks}}]


def test_step_compare_matches_bins_per_kind_and_rank_with_counts() -> None:
    """--step-compare: per kind and (rank, bin) present in both with >= min n rounds, B / A of the medians; per kind
    the median ratio [p10, p90] and the bins left out; --step-compare-pool-ranks pools a bin over ranks."""
    e2e = load("e2e_decompose.py")
    a = _step_run("ctl", {"0": {"bs4/32k-64k": (20.0, 100), "bs8/32k-64k": (40.0, 50), "bs9/32k-64k": (45.0, 5)},
                          "1": {"bs4/32k-64k": (22.0, 30), "bs16/64k-128k": (60.0, 40)}},
                  {"0": {"d3/0k-32k": (250.0, 80)}}, {"0": (8192, 300.0, 500), "1": (8192, 302.0, 400)})
    b = _step_run("trc", {"0": {"bs4/32k-64k": (19.0, 90), "bs8/32k-64k": (44.0, 60), "bs9/32k-64k": (45.0, 50)},
                          "1": {"bs4/32k-64k": (22.0, 10), "bs12/64k-128k": (50.0, 70)}},
                  {"0": {"d3/0k-32k": (255.0, 25)}}, {"0": (8192, 303.0, 450), "1": (8192, 302.0, 410)})
    with tempfile.TemporaryDirectory() as d:
        pa, pb = Path(d) / "a.json", Path(d) / "b.json"
        pa.write_text(json.dumps(a)); pb.write_text(json.dumps(b))
        res = e2e.step_compare([("ctl", str(pa)), ("trc", str(pb))], min_n=20)
        got = [(r["kind"], r["rank"], r["bin"], r["a_n"], r["b_n"], round(r["ratio"], 4)) for r in res["rows"]]
        assert got == [("decode", "0", "bs4/32k-64k", 100, 90, 0.95), ("decode", "0", "bs8/32k-64k", 50, 60, 1.1),
                       ("mix", "0", "d3/0k-32k", 80, 25, 1.02),
                       ("mix-full-budget", "0", "8192 tokens", 500, 450, 1.01),
                       ("mix-full-budget", "1", "8192 tokens", 400, 410, 1.0)]
        dk = res["kinds"]["decode"]
        assert (dk["matched"], dk["rounds_a"], dk["rounds_b"], dk["below_min_n"], dk["only_a"], dk["only_b"]) == \
            (2, 150, 150, 2, 1, 1)  # bs9 (5 rounds) and rank 1 bs4 (10) below 20; bs16 only ctl, bs12 only trc
        assert math.isclose(dk["ratio_median"], 1.025) and math.isclose(dk["ratio_p10"], 0.965)
        assert res["kinds"]["mix-full-budget"]["matched"] == 2
        pooled = e2e.step_compare([("ctl", str(pa)), ("trc", str(pb))], min_n=20, pool_ranks=True)
        row = next(r for r in pooled["rows"] if r["bin"] == "bs4/32k-64k")
        assert (row["rank"], row["a_n"], row["b_n"], row["a_ms"], row["b_ms"]) == ("all", 130, 100, 20.0, 19.0)
        out = subprocess.run([sys.executable, str(HERE / "e2e_decompose.py"), "--step-compare", f"ctl={pa}",
                              "--step-compare", f"trc={pb}", "--out-json", str(Path(d) / "c.json")],
                             capture_output=True, text=True, check=True).stdout
        assert "| decode | 0 | bs4/32k-64k | 20.00 (100) | 19.00 (90) | 0.950 |" in out, out
        assert "| decode | 2 | 150 / 150 | 1.025 [0.965, 1.085] | 2 | 1 | 1 |" in out, out
        assert json.loads((Path(d) / "c.json").read_text())["kinds"]["mix"]["matched"] == 1
        one = subprocess.run([sys.executable, str(HERE / "e2e_decompose.py"), "--step-compare", f"ctl={pa}"],
                             capture_output=True, text=True)
        assert one.returncode == 2 and "takes two LABEL=JSON" in one.stderr
        (Path(d) / "n.json").write_text(json.dumps([{"label": "x"}]))
        none = subprocess.run([sys.executable, str(HERE / "e2e_decompose.py"), "--step-compare", f"ctl={pa}",
                               "--step-compare", f"x={Path(d) / 'n.json'}"], capture_output=True, text=True)
        assert none.returncode == 2 and "no step_table" in none.stderr


STEP_KINDS_FX = HERE / "fixtures" / "step-kinds"


def _step_kinds_fixture(e2e, spans=True):
    import batch_log
    log = STEP_KINDS_FX / "dp8-c1024-cut.log"
    events = batch_log.parse_lines(open(log))
    finished = batch_log.request_lines(open(log))
    win = (batch_log.parse_ts("2026-12-05T13:14:58.121558Z")[0], batch_log.parse_ts("2026-12-05T13:14:59.216172Z")[0])
    sp = e2e._span_requests(str(STEP_KINDS_FX / "dp8-c1024-cut-spans.jsonl"), win) if spans else None
    return e2e.step_kinds(events, win, spans=sp, finished=finished, coverage=0.95), win


def test_step_kinds_cut_rounds_lag_kinds_and_requests() -> None:
    """A cut of two DP ranks' lines (3 decode-only, 5 mixed, 6 decode-only rounds): rounds pair the ranks' lines, a
    round's time is the gap after the next round's dispatch (lag 1: the last mixed round's time is the Mix-sized gap
    after the first decode line), mixed rounds bin by the ranks' median decode requests and largest context, decode
    rounds by the padded graph batch of the busiest rank, and the span's request lands on the round it was scheduled in."""
    e2e = load("e2e_decompose.py")
    res, win = _step_kinds_fixture(e2e)
    assert res["lockstep"]["rounds"] == 12  # 14 rounds; the last two have no following dispatch pair
    assert res["lockstep"]["rounds_all_lines_same_class"] == 12
    assert res["lockstep"]["ranks_with_line"] == {2: 12}
    mix, dec = res["kinds"]["mix-d20-39-c64k-128k"], res["kinds"]["dec-g64-c64k-128k"]
    assert set(res["kinds"]) == {"mix-d20-39-c64k-128k", "dec-g64-c64k-128k"}
    assert mix["rounds"] == 5 and dec["rounds"] == 7
    # mixed round times: dispatch gaps .360->.495, .495->.626, .626->.744, .744->.862, .862->.981 s
    assert abs(mix["step_ms"]["median"] - 118.56) < 0.01 and abs(mix["step_ms"]["p90"] - 133.4) < 0.5
    assert abs(mix["time_s"] - 0.6210) < 0.001 and abs(dec["time_s"] - 0.4128) < 0.001
    assert abs(mix["share_of_rank_time"] - mix["time_s"] / (win[1] - win[0])) < 1e-9
    # rank 0's first Mix line: 40 running, 3 new -> 37 decode requests, 2560 - 6 x 37 = 2338 prompt tokens; the median
    # over both ranks' 10 Mix lines lies between rank 0's largest (2338) and rank 1's smallest (2464)
    assert mix["decode_requests_max_rank"]["median"] == 38 and mix["prefill_tokens_per_step"]["median"] == 2401
    assert 65_000 < mix["decode_context_tokens"]["median"] < 75_200
    assert dec["decode_requests_max_rank"]["median"] == 38 and dec["prefill_tokens_per_step"]["median"] == 0
    # per rank, busiest first: mixed rounds (37, 12) (39, 12) (38, 15) (38, 16) (38, 16) -> medians 38 and 15
    assert mix["decode_requests_by_rank"] == [38, 15] and dec["decode_requests_by_rank"][0] == 38
    assert e2e.decode_rank_profile([{"ranks": {0: {"decode": 5}}}, {"ranks": {1: {"decode": 3}, 2: {"decode": 9}}}],
                                   3) == [7.0, 1.5, 0.0]
    assert mix["prefilled_requests"]["n"] == 1 and dec["prefilled_requests"]["n"] == 0
    assert abs(mix["prefilled_requests"]["prefix_hit_share"] - 59648 / 62553) < 1e-12
    assert res["chosen"] == ["mix-d20-39-c64k-128k", "dec-g64-c64k-128k"] and res["coverage"] > 0.94
    # the lag check: the first mixed round's own gap is decode-sized, the next one Mix-sized
    lc = res["lag_check"]
    assert lc["first_mixed_after_decode_n"] == 1
    assert abs(lc["gap_after_own_line_ms_median"] - 58.34) < 0.01 and abs(lc["gap_after_next_line_ms_median"] - 135.27) < 0.01
    assert res["finished_requests"]["n"] == 2 and res["finished_requests"]["prompt_tokens"]["median"] == (50744 + 9639) / 2
    assert sum(t["rounds"] for t in res["thirds"]) == 12 and res["thirds"][0]["class_share"]["decode"] > 0


def test_step_kinds_shapes_weight_each_rank_by_its_round_time() -> None:
    """--step-kinds-shapes: weighted quantiles take the smallest value whose cumulative weight reaches q; on the cut,
    every decode and mixed rank-round is counted once per rank, weighted by its round's ms, and the shares of each
    histogram and of the rows x context cells sum to 1."""
    e2e = load("e2e_decompose.py")
    q = e2e._wq([(10, 1.0), (20, 1.0), (30, 2.0)], (.25, .5, .75))
    assert q["p25"] == 10 and q["p50"] == 20 and q["p75"] == 30 and abs(q["mean"] - 22.5) < 1e-12
    assert e2e._bin_label(64, (16, 32, 64, 128)) == "[64,128)" and e2e._bin_label(200, (16, 128)) == "[128,inf)"
    import batch_log
    events = batch_log.parse_lines(open(STEP_KINDS_FX / "dp8-c1024-cut.log"))
    win = (batch_log.parse_ts("2026-12-05T13:14:58.121558Z")[0], batch_log.parse_ts("2026-12-05T13:14:59.216172Z")[0])
    res = e2e.step_kinds(events, win, shapes=True)
    sh = res["shapes"]
    assert set(sh) == {"decode", "mixed"}
    assert sh["decode"]["rank_rounds"] == 2 * 7 and sh["mixed"]["rank_rounds"] == 2 * 5
    for c in sh.values():
        assert abs(sum(c["rows_hist"].values()) - 1) < 1e-9 and abs(sum(x["share"] for x in c["rows_x_context"]) - 1) < 1e-9
    # the busiest rank holds 37-39 decode requests in every mixed round: the graph rows lie there, rank 1's 12-16 below
    assert 37 <= sh["mixed"]["graph_rows"]["p10"] <= sh["mixed"]["graph_rows"]["max"] <= 39
    assert 12 <= sh["mixed"]["rows"]["p10"] <= 16 and sh["mixed"]["prompt_tokens"]["max"] >= 2338
    assert sh["mixed"]["prompt_tokens_max_rank"]["p10"] >= sh["mixed"]["prompt_tokens"]["p10"]
    assert sh["mixed"]["prompt_tokens_max_rank"]["max"] == sh["mixed"]["prompt_tokens"]["max"]
    assert "shapes" not in e2e.step_kinds(events, win)
    md = e2e.step_shapes_markdown("cut", sh, 6)
    assert "| decode | rows (decode requests) a rank |" in md and "mixed rows x context, largest cells:" in md


def test_step_kinds_shapes_prompt_edges_band_a_prompt_region() -> None:
    """--step-kinds-shapes-prompt-edges (r3-scr7): the prompt histograms, the busiest rank's among them, take the given
    edges, their shares sum to 1, the quantiles do not move, and a bad edge list is a usage error."""
    e2e = load("e2e_decompose.py")
    import batch_log
    events = batch_log.parse_lines(open(STEP_KINDS_FX / "dp8-c1024-cut.log"))
    win = (batch_log.parse_ts("2026-12-05T13:14:58.121558Z")[0], batch_log.parse_ts("2026-12-05T13:14:59.216172Z")[0])
    base = e2e.step_kinds(events, win, shapes=True)["shapes"]["mixed"]
    sh = e2e.step_kinds(events, win, shapes=True, shape_prompt_edges=(1000, 4000))["shapes"]["mixed"]
    for k in ("prompt_tokens_hist", "prompt_tokens_max_rank_hist"):
        assert list(sh[k]) == ["[0,1000)", "[1000,4000)", "[4000,inf)"], sh[k]
        assert abs(sum(sh[k].values()) - 1) < 1e-9
    assert list(base["prompt_tokens_max_rank_hist"]) == list(base["prompt_tokens_hist"])
    assert sh["prompt_tokens"] == base["prompt_tokens"] and sh["prompt_tokens_max_rank"] == base["prompt_tokens_max_rank"]
    for bad in ("38,30", "0,5", "5,x"):
        r = subprocess.run([sys.executable, str(HERE / "e2e_decompose.py"), "--step-kinds", "--step-kinds-shapes",
                            "--step-kinds-shapes-prompt-edges", bad, "--log", "absent.log", "--window", "1,2",
                            "--decode-log-interval", "1"], capture_output=True, text=True)
        assert r.returncode == 2 and "--step-kinds-shapes-prompt-edges" in r.stderr, (bad, r.stderr[-300:])


def test_step_kinds_shapes_row_edges_band_the_timed_rows() -> None:
    """--step-kinds-shapes-row-edges: the rows and graph rows histograms take the given edges (a band a timed GEMM M),
    their shares still sum to 1, the quantiles do not move, and a bad edge list is a usage error."""
    e2e = load("e2e_decompose.py")
    import batch_log
    events = batch_log.parse_lines(open(STEP_KINDS_FX / "dp8-c1024-cut.log"))
    win = (batch_log.parse_ts("2026-12-05T13:14:58.121558Z")[0], batch_log.parse_ts("2026-12-05T13:14:59.216172Z")[0])
    base = e2e.step_kinds(events, win, shapes=True)["shapes"]
    sh = e2e.step_kinds(events, win, shapes=True, shape_row_edges=(30, 38))["shapes"]
    for c in ("decode", "mixed"):
        for k in ("rows_hist", "graph_rows_hist"):
            assert list(sh[c][k]) == ["[0,30)", "[30,38)", "[38,inf)"]
            assert abs(sum(sh[c][k].values()) - 1) < 1e-9
        assert sh[c]["graph_rows"] == base[c]["graph_rows"] and sh[c]["rows"] == base[c]["rows"]
        # one count a round (not a rank-round), unweighted by its ms
        assert sh[c]["rounds"] == sh[c]["rank_rounds"] // 2 and abs(sum(sh[c]["graph_rows_rounds_hist"].values()) - 1) < 1e-9
    assert "decode graph_rows_rounds_hist (round share):" in e2e.step_shapes_markdown("cut", sh, 6)
    # the mixed rounds' busiest rank holds 37-39 requests: every graph-rows share lies at or above 30
    assert sh["mixed"]["graph_rows_hist"]["[0,30)"] == 0
    for bad in ("38,30", "0,5", "5,x"):
        r = subprocess.run([sys.executable, str(HERE / "e2e_decompose.py"), "--step-kinds", "--step-kinds-shapes",
                            "--step-kinds-shapes-row-edges", bad, "--log", "absent.log", "--window", "1,2",
                            "--decode-log-interval", "1"], capture_output=True, text=True)
        assert r.returncode == 2 and "--step-kinds-shapes-row-edges" in r.stderr, (bad, r.stderr[-300:])
    r = subprocess.run([sys.executable, str(HERE / "e2e_decompose.py"), "--step-kinds", "--step-kinds-shapes-row-edges",
                        "30,38", "--log", "absent.log", "--window", "1,2", "--decode-log-interval", "1"],
                       capture_output=True, text=True)
    assert r.returncode == 2 and "needs --step-kinds-shapes" in r.stderr


def test_step_kinds_lag0_is_step_table_convention_and_stall() -> None:
    e2e = load("e2e_decompose.py")
    import batch_log
    events = batch_log.parse_lines(open(STEP_KINDS_FX / "dp8-c1024-cut.log"))
    win = (batch_log.parse_ts("2026-12-05T13:14:58.121558Z")[0], batch_log.parse_ts("2026-12-05T13:14:59.216172Z")[0])
    r0 = e2e.step_kinds(events, win, lag=0)
    assert r0["kinds"]["mix-d20-39-c64k-128k"]["rounds"] == 5 and r0["lockstep"]["rounds"] == 13
    # its first mixed round takes the decode-sized gap after its own line: p10 of (58.34, 117.98, 118.55, 130.63, 135.27)
    assert abs(r0["kinds"]["mix-d20-39-c64k-128k"]["step_ms"]["p10"] - 82.20) < 0.02
    rs = e2e.step_kinds(events, win, stall_ms=125.0)
    assert rs["kinds"]["stall"]["rounds"] == 2 and "stall" not in rs["chosen"]


def test_step_kinds_trace_part_model_and_spec(tmp_path) -> None:
    """trace_mix_split / trace_decode_share on a kernel_components --trace aggregate, and the step-proxy-spec/1
    document the CLI writes (schema keys, sources with the SHA-256 of SHA256SUMS, mixed kinds' decode-row share)."""
    e2e = load("e2e_decompose.py")
    agg = {"aggregate": {"by_type": {
        "prefill-carrying": {"steps": 10, "wall_ms": 1600.0, "idle_ms": 10.0,
                             "parts": {"attention": 200.0, "routed experts": 600.0, "peer wait (in collectives)": 400.0}},
        "decode-only": {"steps": 4, "wall_ms": 360.0, "shape": {"decode_requests": {"mean": 80.0}},
                        "parts": {"attention": 60.0, "routed experts": 160.0}}},
        "symbols": [
            {"step_type": "prefill-carrying", "part": "attention", "kernel": "gluon_dsv41_selected_attention_gfx950",
             "total_ms": 140.0},
            {"step_type": "prefill-carrying", "part": "attention", "kernel": "gluon_dsv4_prefill_sparse_k32_gfx950",
             "total_ms": 60.0},
            {"step_type": "prefill-carrying", "part": "routed experts", "kernel": "MegaMoEStage2", "total_ms": 600.0},
            {"step_type": "decode-only", "part": "attention", "kernel": "gluon_dsv41_selected_attention_gfx950",
             "total_ms": 56.0}]}}
    tj = tmp_path / "trace.json"; tj.write_text(json.dumps(agg))
    tr = e2e.trace_mix_split(str(tj))
    assert tr["step_wall_ms"] == 160.0 and tr["decode_row_kernel_ms_per_step"] == 14.0
    assert tr["prompt_kernel_ms_per_step"] == 6.0 and tr["attribution_upper_share"] == 90.0 / 160.0
    m = e2e.trace_decode_share(tr, decode=40, prompt=2320)  # rows share 240 / 2560
    # attention: min(15 x 40/80, 20) = 7.5; experts 60 x 0.09375; peer wait 40 x 0.09375
    assert abs(m["share"] - (7.5 + 100 * 240 / 2560) / 160.0) < 1e-12
    assert abs(m["decode_row_kernels_share"] - 14.0 * 0.5 / 160.0) < 1e-12
    cfg = tmp_path / "config.json"; cfg.write_text("{}\n")
    sums = tmp_path / "SHA256SUMS"; sums.write_text("x  y\n")
    spec = tmp_path / "spec.json"
    log = STEP_KINDS_FX / "dp8-c1024-cut.log"
    out = subprocess.run([sys.executable, str(HERE / "e2e_decompose.py"), "--step-kinds", "--log", str(log),
                          "--window", "2026-12-05T13:14:58.121558,2026-12-05T13:14:59.216172",
                          "--step-kinds-spans", str(STEP_KINDS_FX / "dp8-c1024-cut-spans.jsonl"),
                          "--step-kinds-trace", str(tj), "--step-kinds-spec", str(spec), "--spec-commit", "a" * 40,
                          "--spec-configuration", str(cfg), "--spec-chunk-tokens", "2560", "--spec-acceptance", "3.51",
                          "--spec-point", f"cut={sums}"], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    s = json.loads(spec.read_text())
    for k in ("schema", "engine", "commit", "configuration", "configuration_sha256", "layout", "chunk_tokens",
              "acceptance_forced", "verify_rows_per_request", "sources", "coverage", "lockstep", "kinds"):
        assert k in s
    assert s["schema"] == "step-proxy-spec/1" and s["layout"] == {"dp": 8, "ep": 8, "gpus": 8}
    assert s["sources"][0]["sha256sums_sha256"] == e2e.sha256(str(sums)) and s["configuration"] == "config.json"
    kinds = {k["name"]: k for k in s["kinds"]}
    mk = kinds["mix-d20-39-c64k-128k"]
    assert mk["type"] == "mixed" and mk["rounds_per_rank"] == 5 and mk["prefill_prompt_tokens"] == 62553
    assert mk["decode_rows_share_of_step_source"].startswith("kernel trace")
    assert 0 < mk["decode_rows_share_of_step"] < 1 and kinds["dec-g64-c64k-128k"]["prefill_tokens_per_step"] == 0
    assert mk["decode_requests_by_rank"] == [38, 15] and "busiest first" in s["decode_composition_rule"]
    assert set(mk["measured_step_ms"]) == {"p10", "median", "p90", "mean"}
    # a spec that recorded the split gives it back unchanged (the kernel traces are seldom kept), and so the same spec
    assert e2e.trace_mix_split(str(spec)) == s["trace_mix_split"] == json.loads(json.dumps(tr))
    spec2 = tmp_path / "spec2.json"
    out = subprocess.run([sys.executable, str(HERE / "e2e_decompose.py"), "--step-kinds", "--log", str(log),
                          "--window", "2026-12-05T13:14:58.121558,2026-12-05T13:14:59.216172",
                          "--step-kinds-spans", str(STEP_KINDS_FX / "dp8-c1024-cut-spans.jsonl"),
                          "--step-kinds-trace", str(spec), "--step-kinds-spec", str(spec2), "--spec-commit", "a" * 40,
                          "--spec-configuration", str(cfg), "--spec-chunk-tokens", "2560", "--spec-acceptance", "3.51",
                          "--spec-point", f"cut={sums}"], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert spec2.read_bytes() == spec.read_bytes()


def test_step_kinds_spec_finished_fallback() -> None:
    """Without spans a mixed kind has no prompt length or hit share; --step-kinds-finished-fallback takes them (and a
    missing decode context) from the window's finished requests and names the source; with spans nothing changes."""
    e2e = load("e2e_decompose.py")
    res, _ = _step_kinds_fixture(e2e, spans=False)
    meta = {"engine": "tokenspeed", "commit": "a" * 40, "configuration": "c.json", "configuration_sha256": "0" * 64,
            "layout": {"dp": 2, "ep": 2, "gpus": 2}, "chunk_tokens": 2560, "acceptance_forced": 3.51, "sources": []}
    plain = {k["name"]: k for k in e2e.step_kinds_spec(res, meta)["kinds"]}
    assert plain["mix-d20-39-c64k-128k"]["prefill_prompt_tokens"] is None
    res["kinds"]["mix-d20-39-c64k-128k"]["decode_context_tokens"] = e2e._dist([])  # as a run without Decode lines
    fb = {k["name"]: k for k in e2e.step_kinds_spec(res, meta, finished_fallback=True)["kinds"]}
    mk = fb["mix-d20-39-c64k-128k"]
    f = res["finished_requests"]
    assert mk["prefill_prompt_tokens"] == round((50744 + 9639) / 2) and mk["prefill_prefix_hit_share"] == round(
        f["prefix_hit_share"], 4)
    assert "2 finished requests" in mk["prefill_prompt_source"]
    assert mk["decode_context_tokens"] == round((50744 + 9639) / 2) and "decode_context_source" in mk
    dk = fb["dec-g64-c64k-128k"]
    assert dk["prefill_prompt_tokens"] == 0 and "prefill_prompt_source" not in dk and "decode_context_source" not in dk
    with_spans, _ = _step_kinds_fixture(e2e)
    assert e2e.step_kinds_spec(with_spans, meta, finished_fallback=True) == e2e.step_kinds_spec(with_spans, meta)


def test_step_kinds_spec_refuses_a_kind_without_a_prompt_length(tmp_path) -> None:
    """The cut's batch lines without its span: --step-kinds-spec alone would write a mixed kind with null
    prefill_prompt_tokens, which step_proxy.py plan cannot run; it exits 2 naming --step-kinds-finished-fallback and
    writes nothing. With the fallback the spec is written and plans; with the fallback but no finished-request line
    in the window (the cut's two request lines dropped) it is refused again."""
    import step_proxy
    cfg = tmp_path / "config.json"; cfg.write_text("{}\n")
    sums = tmp_path / "SHA256SUMS"; sums.write_text("x  y\n")
    log = STEP_KINDS_FX / "dp8-c1024-cut.log"
    no_finished = tmp_path / "no-finished.log"
    no_finished.write_text("".join(x for x in open(log) if "ts_request_finished" not in x))

    def write_spec(lg, spec, *extra):
        return subprocess.run([sys.executable, str(HERE / "e2e_decompose.py"), "--step-kinds", "--log", str(lg),
                               "--window", "2026-12-05T13:14:58.121558,2026-12-05T13:14:59.216172",
                               "--step-kinds-spec", str(spec), "--spec-commit", "a" * 40, "--spec-configuration",
                               str(cfg), "--spec-chunk-tokens", "2560", "--spec-acceptance", "3.51",
                               "--spec-layout", "dp=2,ep=2,gpus=2", "--spec-point", f"cut={sums}", *extra],
                              capture_output=True, text=True)
    out = write_spec(log, tmp_path / "plain.json")
    assert out.returncode == 2 and "--step-kinds-finished-fallback" in out.stderr, out.stderr
    assert "mix-d20-39-c64k-128k" in out.stderr and not (tmp_path / "plain.json").exists()
    out = write_spec(log, tmp_path / "fb.json", "--step-kinds-finished-fallback")
    assert out.returncode == 0, out.stderr
    p = step_proxy.plan(step_proxy.load_spec(tmp_path / "fb.json"))
    assert p["streams"]["mix-d20-39-c64k-128k"]["prompt_tokens"] == round((50744 + 9639) / 2)
    out = write_spec(no_finished, tmp_path / "nofin.json", "--step-kinds-finished-fallback")
    assert out.returncode == 2 and "no finished request" in out.stderr and not (tmp_path / "nofin.json").exists()


def test_step_kinds_request_sample() -> None:
    """request_sample keeps every len/n-th request's own [prompt, cached] in scheduling order; the spec lists a
    mixed kind's sample only with request_sample N > 0."""
    e2e = load("e2e_decompose.py")
    reqs = [{"prompt_tokens": 1000 + i, "cached_tokens": i} for i in range(1000)]
    smp = e2e.request_sample(reqs, 256)
    assert len(smp) == 256 and smp[0] == [1000, 0] and smp[1] == [1003, 3] and smp[-1] == [1996, 996]
    assert e2e.request_sample(reqs[:3], 256) == [[1000, 0], [1001, 1], [1002, 2]] and e2e.request_sample([]) == []
    res, _ = _step_kinds_fixture(e2e)
    meta = {"engine": "tokenspeed", "commit": "a" * 40, "configuration": "c.json", "configuration_sha256": "0" * 64,
            "layout": {"dp": 2, "ep": 2, "gpus": 2}, "chunk_tokens": 2560, "acceptance_forced": 3.51, "sources": []}
    k = {x["name"]: x for x in e2e.step_kinds_spec(res, meta, request_sample=8)["kinds"]}
    assert k["mix-d20-39-c64k-128k"]["prefill_request_sample"] == [[62553, 59648]]
    assert "prefill_request_sample" not in k["dec-g64-c64k-128k"]
    assert all("prefill_request_sample" not in x for x in e2e.step_kinds_spec(res, meta)["kinds"])


def _extend_lines():
    """Three ranks, 32 rounds 100 ms apart after one decode round (each rank's context, 150k): 20 with every rank
    extending (Mix: 90 decode rows, 100 on rank 0, beside a chunk), then 12 in which rank 0 (the busiest) only decodes
    beside the others' chunks (a gate-off hour's light rank)."""
    import batch_log
    t0, lines = 1_800_000_000.0, []
    for r in range(3):
        lines.append(batch(t0 - 0.1, "Decode", r, running_req=100 if r == 0 else 90, seq=150000.0))
    for i in range(32):
        t = t0 + 0.1 * i
        for r in range(3):
            if i >= 20 and r == 0:
                lines.append(batch(t, "Decode", r, running_req=100, seq=150000.0))
            else:
                d = 100 if r == 0 else 90
                lines.append(batch(t + 0.001 * r, "Mix", r, new_seq=1, new_token=2560, running_req=d + 1))
    return batch_log.parse_lines(lines), (t0, t0 + 3.2)


def test_step_kinds_split_extend_marks_the_ranks_that_extend() -> None:
    """--step-kinds-split-extend: a mixed round in which every rank extends is '-xall', one in which a rank only
    decodes '-xpart'; the spec's mixed kinds carry extend_ranks, the rounds per count, each busiest-first position's
    extend share and extend_by_rank (the positions that extend most often); without the split names and spec are
    unchanged."""
    e2e = load("e2e_decompose.py")
    events, win = _extend_lines()
    edges = (20, 40, 70, 90, 110)
    plain = e2e.step_kinds(events, win, mix_edges=edges)
    assert set(plain["kinds"]) == {"mix-d90-109-c128k-256k"} and not plain["split_extend"]
    res = e2e.step_kinds(events, win, mix_edges=edges, split_extend=True)
    xall, xpart = res["kinds"]["mix-d90-109-c128k-256k-xall"], res["kinds"]["mix-d90-109-c128k-256k-xpart"]
    assert xall["rounds"] == 20 and xpart["rounds"] == 12 - 2  # the last two rounds have no following pair
    assert xall["extend_ranks_rounds"] == {3: 20} and xpart["extend_ranks_rounds"] == {2: 10}
    # busiest first: rank 0 (100 decode rows) is position 0 and decodes only in every -xpart round
    assert xpart["decode_requests_by_rank"] == [100, 90, 90] and xpart["extend_share_by_rank"] == [0.0, 1.0, 1.0]
    assert e2e.extend_by_rank([0.8, 0.9, 0.9, 0.7], 3) == [1, 1, 1, 0]
    assert e2e.extend_by_rank([0.5, 0.5, 0.9], 2) == [1, 0, 1]
    meta = {"engine": "tokenspeed", "commit": "a" * 40, "configuration": "c.json", "configuration_sha256": "0" * 64,
            "layout": {"dp": 3, "ep": 3, "gpus": 3}, "chunk_tokens": 2560, "acceptance_forced": 3.51, "sources": []}
    spec = e2e.step_kinds_spec(res, meta)
    k = {x["name"]: x for x in spec["kinds"]}
    assert k["mix-d90-109-c128k-256k-xpart"]["extend_ranks"] == 2
    assert k["mix-d90-109-c128k-256k-xpart"]["extend_by_rank"] == [0, 1, 1]
    assert k["mix-d90-109-c128k-256k-xpart"]["extend_ranks_rounds"] == {"2": 10}
    assert k["mix-d90-109-c128k-256k-xall"]["extend_by_rank"] == [1, 1, 1] and "extend_rule" in spec
    assert "extend_by_rank" not in e2e.step_kinds_spec(plain, meta)["kinds"][0]
    assert "extend_rule" not in e2e.step_kinds_spec(plain, meta)
    assert "Extending ranks per chosen mixed kind" in e2e.step_kinds_markdown("x", res)
    # --spec-recipe-env: the source run's recipe variables beyond its configuration's, after the configuration
    env = {"RECIPE_PREFILL_ATTEMPT_INTERVAL": "default", "RECIPE_PREFILL_ANY_ATTEMPT_INTERVAL": "default"}
    with_env = e2e.step_kinds_spec(res, dict(meta, recipe_env=env))
    keys = list(with_env)
    assert with_env["recipe_env"] == env and keys.index("recipe_env") == keys.index("configuration_sha256") + 1
    assert {k: v for k, v in with_env.items() if k != "recipe_env"} == spec and "recipe_env" not in spec


def _gate14_log(T, waves=40, mix_s=0.9666, decode_s=0.050, mix_mix=((5, 0.009), (17, 0.009), (29, 0.009))):
    """One rank at --decode-log-interval 1 under a 14/14 attention-DP gate at a 32k step (r16-confirm's and r17-hour's
    hours): a Mix round of 27,090 prompt tokens beside 160 decode rows about every 15 rounds, 966.6 ms, the rounds
    between decode-only, 50 ms; at the waves in mix_mix a short Mix round (9 ms) runs just before the long one, the
    only Mix -> Mix line pairs. Lines are written as TokenSpeed's overlap scheduler writes them (batch_log.ROUND_LAG):
    round k+1's line at the end of round k-1, so the gap after a Mix line is the decode round before it and the long
    gap comes one line later. The log starts with a decode round's line. Returns (lines, end, truth)."""
    extra = dict(mix_mix)
    rounds = [("Decode", decode_s)]
    for w in range(waves):
        if w in extra:
            rounds.append(("Mix", extra[w]))
        rounds.append(("Mix", mix_s))
        rounds += [("Decode", decode_s)] * 14
    rounds.append(("Decode", decode_s))
    times = [T, T + decode_s]  # line k+1 = line k + round k-1's time (the first gap: a decode round before the log)
    for k in range(1, len(rounds) - 1):
        times.append(times[-1] + rounds[k - 1][1])
    lines = [batch(t, "Mix", 0, new_seq=1, new_token=27090 + 160, running_req=161) if kind == "Mix" else
             batch(t, "Decode", 0, running_req=161, gen=3000.0, acc=3.24) for (kind, _), t in zip(rounds, times)]
    # the rounds the lines time (every gap but the last line's): round k-1 for the gap after line k, k >= 1
    timed = rounds[:len(times) - 2]
    mix = [d for kind, d in timed if kind == "Mix"]
    return lines, times[-1], {"prefill_s": sum(mix), "prefill_rounds": sum(kind == "Mix" for kind, _ in rounds)}


def test_prefill_rounds_from_lines_reads_a_gated_32k_window() -> None:
    """On a gate-14 32k window the default rule bounds each Mix -> Decode gap by the chunk median of the few Mix -> Mix
    gaps and counts the 966.6 ms Mix rounds as decode, as r16-confirm's gap table read (prefill round 9.11 ms);
    --prefill-rounds-from-lines times each round by the gap after the next line (ROUND_LAG, the overlap scheduler's
    lag) and books a Mix round whole as prefill, as batch_log.py gate does (taking the gap after the Mix line's own
    read the decode round before it: r17-hour's 71 ms rounds). The default is unchanged; the rule needs
    --decode-log-interval 1; --gap-acceptance replaces the lines' acceptance (3.24 here, the server counters' 3.5047
    in r16-confirm) and says so."""
    e2e = load("e2e_decompose.py")
    T = 1_800_000_000.0
    lines, end, truth = _gate14_log(T)
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "server.log"
        log.write_text("".join(lines))
        base = e2e.decompose(str(log), window=(T, end), decode_log_interval=1)
        fixed = e2e.decompose(str(log), window=(T, end), decode_log_interval=1, prefill_rounds_from_lines=True)
        b, f = e2e.gap_parts(base)["all"], e2e.gap_parts(fixed)["all"]
        assert b["prefill_rounds"] == f["prefill_rounds"] == truth["prefill_rounds"] == 43
        assert b["prefill_round_ms"] < 60 and b["prefill_time_s"] < 3.0  # the misattribution
        assert abs(f["prefill_time_s"] - truth["prefill_s"]) < 1e-3
        assert abs(f["prefill_round_ms"] - 1e3 * truth["prefill_s"] / truth["prefill_rounds"]) < 1e-3
        assert abs(f["prefill_time_s"] + f["decode_time_s"] - (b["prefill_time_s"] + b["decode_time_s"])) < 1e-6
        assert fixed["prefill_round_rule"] == e2e.PREFILL_ROUNDS_FROM_LINES_RULE and "prefill_round_rule" not in base
        # --step-table's prefill rounds with decode resident time each round the same way under the rule
        resident = e2e.step_table(str(log), 1, (T, end), prefill_rounds_from_lines=True)["ranks"]["0"][
            "prefill_rounds_with_decode_resident"]
        assert resident["n"] == truth["prefill_rounds"] and abs(resident["time_s"] - truth["prefill_s"]) < 1e-3
        assert e2e.step_table(str(log), 1, (T, end))["ranks"]["0"]["prefill_rounds_with_decode_resident"][
            "time_s"] < 3.0
        try:
            e2e.decompose(str(log), window=(T, end), decode_log_interval=40, prefill_rounds_from_lines=True)
            raise AssertionError("interval 40 accepted")
        except ValueError as error:
            assert "--decode-log-interval 1" in str(error)
        # the gap table: acceptance from the lines unless --gap-acceptance gives the server's
        paths = []
        for name, run in (("a", base), ("b", fixed)):
            path = Path(d) / f"{name}.json"
            path.write_text(json.dumps([run]))
            paths.append(str(path))
        res = e2e.gap_table([("ref", paths[0], None), ("x", paths[1], None)], acceptance={"x": 3.5047})
        ref, x = (s["all"] for s in res["sides"])
        assert abs(ref["acceptance"] - 3.24) < 1e-9 and ref["acceptance_source"].startswith("lines")
        assert x["acceptance"] == 3.5047 and abs(x["acceptance_lines"] - 3.24) < 1e-9
        assert x["acceptance_source"].startswith("given: --gap-acceptance")
        try:
            e2e.gap_table([("ref", paths[0], None)], acceptance={"nosuch": 3.5})
            raise AssertionError("unknown label accepted")
        except ValueError as error:
            assert "--gap-acceptance names labels ['nosuch']" in str(error)
        out = Path(d) / "cli.json"
        cli = [sys.executable, str(HERE / "e2e_decompose.py"), "--log", str(log), "--window",
               f"{ts(T)},{ts(end)}", "--prefill-rounds-from-lines", "--out-json", str(out)]
        done = subprocess.run(cli, capture_output=True, text=True)
        assert done.returncode == 2 and "need --decode-log-interval 1" in done.stderr
        done = subprocess.run(cli + ["--decode-log-interval", "1"], capture_output=True, text=True)
        assert done.returncode == 0, done.stderr
        assert abs(json.loads(out.read_text())[0]["ranks"]["0"]["prefill_time_s"] - truth["prefill_s"]) < 1e-3
        done = subprocess.run([sys.executable, str(HERE / "e2e_decompose.py"), "--gap-table", f"ref={paths[0]}",
                               "--gap-acceptance", "ref=x"], capture_output=True, text=True)
        assert done.returncode == 2 and "A is a number" in done.stderr


def test_decode_context_quantiles_weights_requests_by_osl(tmp_path) -> None:
    """--decode-contexts: a request spans ISL .. ISL + OSL in decode, weighted by OSL; warmup, errors and OSL < 2
    are left out; representative contexts are the weighted quantiles at (k + 0.5) / n."""
    e2e = load("e2e_decompose.py")
    pe = tmp_path / "profile_export.jsonl"
    rec = lambda isl, osl, phase="profiling", **kw: json.dumps(dict(  # noqa: E731
        metadata={"benchmark_phase": phase}, metrics={"input_sequence_length": {"value": isl},
                                                      "output_sequence_length": {"value": osl}}, **kw))
    pe.write_text("\n".join([rec(1000, 100), rec(3000, 300), rec(9000, 900, "warmup"), rec(5000, 1),
                             rec(7000, 50, error="x")]) + "\n")
    x = e2e.decode_context_quantiles(str(pe), 4, points=100)
    assert x["requests"] == 2 and x["decode_tokens"] == 400
    # weights 100 and 300 over [1000, 1100) and [3000, 3300): mean = (100 * 1050 + 300 * 3150) / 400
    assert abs(x["mean"] - 2625.0) < 1e-6
    assert x["representative"][0] < 1100 and all(3000 <= c < 3300 for c in x["representative"][1:])
    assert x["max"] < 3300 and x["p10"] < 1100 <= 3000 <= x["p50"]
    # the command line: --decode-contexts alone (no server log), its JSON printed and written to --out-json
    out = tmp_path / "contexts.json"
    done = subprocess.run([sys.executable, str(HERE / "e2e_decompose.py"), "--decode-contexts", str(pe),
                           "--decode-context-quantiles", "4", "--out-json", str(out)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == json.loads(out.read_text()) == e2e.decode_context_quantiles(str(pe), 4)


def test_service_clock_overlap_and_excess():
    e = load("e2e_decompose.py")
    rows = [dict(t=i, G=1, P=int(i == 0), chunks=int(i == 0), kind="M" if i == 0 else "D",
                 ms=1000 if i < 3 else None) for i in range(5)]
    clock = e.ServiceClock(rows, 0, 1)
    assert clock.assign(0, 10, 2) == (2_000_000_000, 4_000_000_000)
    assert clock.assign(0, 10, 3) is None
    assert clock.assign(2_000_000_001, 2_100_000_000, 1) is None
    a = clock.audit()
    assert (a["excess_rows"], a["prompt_excess"], a["advancing"], a["untimed_rows"]) == (2, 1, 4, 2)


def test_service_clock_reserves_eligible_chunks_and_advances():
    e = load("e2e_decompose.py")
    rows = [dict(t=i, G=1, P=1, chunks=2, kind="M", ms=1000) for i in range(6)]
    clock = e.ServiceClock(rows, 0, 0, reserve=True)
    sec = 10**9
    assert clock.assign(1, 1, 2) == (2*sec, 4*sec)
    assert clock.assign(1, 1, 2) == (4*sec, 6*sec)
    assert clock.assign(1, 1, 0) == (2*sec, 2*sec)
    assert clock.assign(1, 1, 0) == (3*sec, 3*sec)
    assert clock.assign(0, 6*sec, 1) is None
    result = clock.audit()
    assert result["advancing"] == 4 and result["excess_rows"] == result["prompt_excess"] == 0


def _rank_limits(**changes):
    from e2e_decompose import RankLimits
    return RankLimits(**(dict(ranks=8, width=6, slots=160, budget=32768, chunk=8192, window=128) | changes))


def test_rank_calendar():
    import pytest
    model = load("e2e_decompose.py").RankCalendar
    rounds = [(i, i*10, i*10+8, 0, 1, 1) for i in range(1, 7)]
    cal = model(rounds, "T", limits=_rank_limits(slots=2, budget=15, chunk=8, window=0))
    a, b, c = [dict(k=k, scheduled=x, ready=t, n=n, tail=1)
               for k, x, t, n in [(1, 8, 10, 2), (2, 13, 10, 1), (3, 2, 11, 0)]]
    for row in (c, b, a):
        cal.add(row)
    for t, i in cal.openings:
        cal.open(t, i)
    assert a["placed"] == [(1, 8)] and a["pair"] == (18, 38)
    assert b["placed"] == [(1, 7), (2, 6)] and b["pair"] == (28, 38)
    assert c["placed"] == [(5, 2)] and c["pair"] == (58, 58)
    assert cal.audit()["rows"] == 6
    assert cal.audit()["peak"] == 2
    with pytest.raises(ValueError):
        _rank_limits(width=5)
    with pytest.raises(ValueError):
        _rank_limits(ranks=7)
    with pytest.raises(ValueError):
        model(rounds[::-1], "V", limits=_rank_limits())
    sparse = model([rounds[0], rounds[2]], "V", limits=_rank_limits())
    missing = dict(k=1, scheduled=2, ready=0, n=1, tail=0)
    sparse.add(missing)
    sparse.open(10, 1)
    assert "pair" not in missing and sparse.audit()["unsupported"] == 1


def test_rank_final_window_and_small_residual():
    model = load("e2e_decompose.py").RankCalendar
    rounds = [(i, i, i+2, 0, 8192, 1) for i in (1, 2, 3)]
    # 8232 leaves a final window of 128. Only a strictly capped allocation
    # lets a later cold request use the remainder (as at rank 0, index 2642).
    for budget, cold in [(8191, []), (8192, []), (8193, [(1, 89)])]:
        cal = model(rounds, "T", limits=_rank_limits(budget=budget))
        a, b, c = [dict(k=k, scheduled=x, ready=0, n=0, tail=1, replay=y)
                   for k, x, y in [(1, 8232, 0), (2, 300, 128), (3, 600, 0)]]
        for row in (a, b, c):
            cal.add(row)
        cal.open(1, 1)
        assert a["placed"] == [(1, 8104)] and c["placed"] == cold
        assert not b["placed"]
        cal.open(2, 2)
        assert a["placed"][-1] == (2, 128) and b["placed"] == [(2, 300)]

    # Rank 0, 10654: a partial holds the last three positions. At 11776
    # a completed prompt leaves 26 and the first waiting hit cannot start.
    for budget, demand, expected in [(2690, 2815, []), (2690, 2664, [(1, 26)])]:
        cal = model(rounds, "T", limits=_rank_limits(budget=budget))
        for k, size, cost in [(1, demand, 128), (2, 2544, 128), (3, 2406, 0)]:
            cal.add(dict(k=k, scheduled=size, ready=0, n=0, tail=0, replay=cost))
        cal.open(1, 1)
        assert not cal.requests[1]["placed"]
        assert cal.requests[2]["placed"] == expected


def test_rank_calendar_residents_return_in_submission_order():
    model = load("e2e_decompose.py").RankCalendar
    cal = model([(i, i, i+2, 0, 1, 1) for i in (1, 2, 3)], "T", limits=_rank_limits(budget=15000))
    # As on rank 7, 4941 starts before 4940. It retains resident priority
    # only until both are resident.
    for k, size, cost in [(1, 8192, 0), (2, 6724, 0), (4940, 21442, 128), (4941, 50336, 0)]:
        cal.add(dict(k=k, scheduled=size, ready=k, n=0, tail=0, replay=cost))
    for t, i in cal.openings:
        cal.open(t+5000, i)
    older, newer = cal.requests[-2:]
    assert older["placed"] == [(2, 6808), (3, 8192)]
    assert newer["placed"] == [(1, 84), (2, 8192), (3, 6808)]


def test_rank_calendar_complete_profile():
    import sqlite3
    import pytest
    from contextlib import closing

    model = load("e2e_decompose.py")
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("create table groups(i integer primary key, window, complete)")
        db.executemany("insert into groups values (?,?,1)", enumerate(
            ["warmup", "sending", "grace", "cancel_wait", "drain"], 1))
        assert list(model._ts_profile_indices(db)) == [2, 3, 4]
        db.execute("update groups set complete=0 where i=3")
        with pytest.raises(ValueError, match="complete"):
            model._ts_profile_indices(db)
        db.execute("delete from groups where i=3")
        with pytest.raises(ValueError, match="contiguous"):
            model._ts_profile_indices(db)


def test_rank_calendar_order_and_inversions():
    model = load("e2e_decompose.py")
    # Two capped partials, a completion that rotates ahead of them, and
    # a cold request that can start in the last 26 positions.
    chunks = [[[2, 8192], [3, 808]], [[2, 8192], [3, 808]], [[2, 8192]],
              [[2, 8166]], [[3, 300]], [[2, 26], [3, 274]]]
    order = [[2, 3, 8192], [2, 4, 8166], [2, 1, 8192], [2, 2, 8192], [2, 6, 26],
             [3, 1, 808], [3, 2, 808], [3, 6, 274], [3, 5, 300]]
    requests = [dict(k=k, ready=0, scheduled=sum(n for _, n in parts), n=0, tail=0, replay=128 if k == 5 else 0,
                     release=parts[-1][0], chunks=parts, first=parts[0][0], cancel=True)
                for k, parts in enumerate(chunks, 1)]
    rank = dict(rounds=[[1, 1, None, 0, 0, 0], [2, 2, 3, 0, 32768, 5], [3, 3, 4, 0, 2190, 4]],
                requests=requests, prompt_order=order)
    data = dict(engine="T", ranks=[rank])
    audit = model.rank_check(data, limits=_rank_limits())[0]["audit"]
    assert audit["same_order"] == 9 and audit["order_exact"] == 1
    assert audit["same"] == 3 and audit["same_release"] == 6
    assert audit["inversions"] == audit["predicted_inversions"] == audit["same_inverted_first"] == 1
    order[2], order[3] = order[3], order[2]
    audit = model.rank_check(data, limits=_rank_limits())[0]["audit"]
    assert audit["same_order"] == 7 and audit["order_exact"] == 0 and audit["same_chunks"] == 6


def test_rank_rounds_no_client_exports(tmp_path):
    model = load("e2e_decompose.py")
    (tmp_path/"aiperf").mkdir()
    (tmp_path/"aiperf/aiperf.log").write_text(
        "PhaseRecordsStats(phase=CreditPhase.PROFILING, phase_index=0, start_ns=1800000000000000000, "
        "sent_end_ns=1800000001000000000, requests_end_ns=1800000002000000000)\n")
    (tmp_path/"server.stderr.log").write_text("".join(
        batch(1800000000+i, "Decode", d, running_req=d+1) for i in range(4) for d in range(8)))
    data = model.rank_rounds(tmp_path, "T", _rank_limits(), 3)
    assert data["streams"][3] == [[0, 0, 2000000000, 4, 0, 0], [1, 1000000000, None, 4, 0, 0],
                                  [2, 2000000000, None, 4, 0, 0]]


def test_rank_calendar_sparse_activity():
    model = load("e2e_decompose.py").RankCalendar
    cal = model([(0, 1, 2, 0, 1, 1), (2, 5, 6, 1, 0, 0)], "V", limits=_rank_limits())
    cal.add(dict(k=0, scheduled=1, ready=0, n=1, tail=1))
    cal.open(1, 0)
    assert list(cal.activity()) == [(0, 1, (0, 1, 1), (0, 1, 1), 0), (2, 5, (1, 0, 0), (1, 0, 0), 1)]
    assert cal.audit()["no_pair"] == 1


def _rank_inputs(root, engine, cancel_at):
    from contextlib import closing
    import sqlite3

    ts = engine == "T"
    database, links, credits = root/"device", root/"links", root/"credits"
    summary = dict(engine="tokenspeed" if ts else "vllm", windows_ns=[], profile_ns=[1, 20],
                   client_prefixes={}, counts={})
    with closing(sqlite3.connect(database)) as db, closing(sqlite3.connect(credits)) as native, links.open("w") as f:
        db.executescript("""
            create table meta(name,value);
            create table groups(i,window,complete,dispatch_wall_ns);
            insert into groups values (1,'sending',1,10), (2,'grace',1,15), (3,'drain',1,20);
            create table admission(dp,k,credit,first_i,first_row,queue,rid,phase_index);
            create table launch(dp,i,live,tokens,chunks,host,rows,dispatch);
        """)
        db.execute("insert into meta values('summary',?)", (json.dumps(summary),))
        native.execute("create table attempts(credit, receive_mono_ns, phase_index)")
        queue = dict(registered=2, release=[2]) if ts else dict(register=[1, 2])
        host = dict(agreement=[3], commit=4) if ts else dict(schedule=3, update=[3, 4])
        decode = dict(agreement=[5], commit=6) if ts else dict(schedule=5, update=[5, 6])
        rows = [[1, 6, "verified" if ts else "handed"]]
        for dp in range(8):
            receipt = cancel_at.get(dp, 7)
            native.execute("insert into attempts values(?,?,1)", (dp, receipt))
            db.execute("insert into admission values(?,1,?,1,0,?,?,1)", (dp, dp, json.dumps(queue), dp))
            db.execute("insert into launch values(?,1,1,10,1,?,'[[1,10,\"prompt\"]]',1)", (dp, json.dumps(host)))
            db.execute("insert into launch values(?,2,1,6,0,?,?,2)", (dp, json.dumps(decode), json.dumps(rows)))
            print(json.dumps(dict(dp=dp, key=1, rid=dp, labels=["profile"], client=None,
                                  observation=dict(credit=dp, clocks=dict(receive=receipt, start=1)),
                                  work=dict(prompt=10, cached=0, replay=0, scheduled=10, chunks=1, rows=1,
                                            advancing=1, handed=1, cancelled=dp in cancel_at),
                                  service_ns=dict(first=3, last=6, finish=6, admit=2))), file=f)
        db.commit()
        native.commit()
    return database, links, credits


def test_rank_observations_use_configured_budget(tmp_path):
    import pytest
    model = load("e2e_decompose.py")
    for engine in ("T", "V"):
        root = tmp_path/engine
        root.mkdir()
        inputs = _rank_inputs(root, engine, dict.fromkeys(range(8), 5))
        path = root/"calendar"
        with pytest.raises(ValueError, match="rank budget"):
            model.rank_observations(engine, *inputs, path, limits=_rank_limits(budget=9))
        assert not path.exists()
        result = model.rank_observations(engine, *inputs, path, limits=_rank_limits())
        assert result["counts"]["observed_tokens"] == 80
        assert json.loads(path.read_bytes())["ranks"][7]["rounds"] == [[1, 3, 4, 0, 10, 1], [2, 5, 6, 1, 0, 0]]


def _check_rank_returns(tmp_path, engine):
    from e2e_decompose import rank_observations

    # The prompt starts at 3 and decode at 5. Neither counts at equality.
    for name, cancel_at, tokens, rows in [
        ("all", dict.fromkeys(range(8), 2), 80, 8),
        ("none", {}, 0, 0),
        ("mixed", {1: 2, 3: 3, 5: 5}, 10, 2),
    ]:
        root = tmp_path/name
        root.mkdir()
        path = root/"calendar"
        inputs = _rank_inputs(root, engine, cancel_at)
        counts = rank_observations(engine, *inputs, path, limits=_rank_limits())["counts"]
        assert counts["requests"] == counts["observed_chunks"] == counts["observed_rows"] == 8
        assert counts["observed_tokens"] == counts["scheduled"] == 80
        assert counts["cancelled"] == counts["late_finish"] == len(cancel_at)
        assert (counts["after_return_tokens"], counts["after_return_rows"]) == (tokens, rows)
        ranks = json.loads(path.read_bytes())["ranks"]
        assert len(ranks) == 8
        for dp, rank in enumerate(ranks):
            request, = rank["requests"]
            assert request["cancel"] == (dp in cancel_at)
            assert request["chunks"] == [[1, 10]]
            assert rank["rounds"] == [[1, 3, 4, 0, 10, 1], [2, 5, 6, 1, 0, 0]]
            if engine == "T":
                assert rank["prompt_order"] == [[1, 1, 10]]


def test_rank_observations_tokenspeed_returns(tmp_path):
    _check_rank_returns(tmp_path, "T")


def test_rank_observations_vllm_returns(tmp_path):
    _check_rank_returns(tmp_path, "V")


def test_rank_observations_invalid_launch(tmp_path):
    from contextlib import closing
    import sqlite3
    import pytest
    from e2e_decompose import rank_observations

    for engine in ("T", "V"):
        for name, cancel_at in [("all", dict.fromkeys(range(8), 5)), ("none", {})]:
            for sql, message in [
                ("""update launch set host='{"agreement":[null]}' where i=2""", "missing schedule"),
                ("update admission set first_row=1", "invalid first use"),
            ]:
                root = tmp_path/engine/name/message
                root.mkdir(parents=True)
                inputs = _rank_inputs(root, engine, cancel_at)
                path = root/"calendar"
                with closing(sqlite3.connect(inputs[0])) as db:
                    db.execute(sql)
                    db.commit()
                with pytest.raises(ValueError, match=message):
                    rank_observations(engine, *inputs, path, limits=_rank_limits())
                assert not path.exists()


def test_rank_permission_overrides_work():
    import pytest
    from e2e_decompose import RankCalendar

    rounds = [(1, 10, 20, 1, 0, 0), (2, 20, 30, 1, 2, 1), (4, None, None, 0, 0, 0), (5, 50, 60, 1, 0, 0)]
    cal = RankCalendar(rounds, "V", limits=_rank_limits(chunk=3, budget=8))
    assert cal.openings == [(20, 2)]
    with pytest.raises(ValueError, match="incompatible"):
        cal.use_permissions({1: "allow"})
    cal.use_permissions({1: "allow", 2: "defer", 4: "dummy", 5: "allow"})
    rows = [dict(k=k, scheduled=size, replay=replay, ready=t, n=0, tail=0)
            for k, size, replay, t in [(1, 12, 0, 10), (2, 1, 0, 20), (3, 129, 128, 20), (4, 1, 0, 20)]]
    for r in rows:
        cal.add(r)
    assert cal.openings == [(10, 1), (20, 2), (50, 5)]
    cal.open(10, 1)
    assert cal.open(20, 2) == [rows[1]]
    assert [r["placed"] for r in rows] == [[(1, 8)], [(2, 1)], [], []]
    cal.open(50, 5)
    assert rows[0]["placed"][-1] == (5, 3) and cal.audit()["unsupported"] == 1


def test_rank_tokenspeed_group_support():
    import pytest
    from e2e_decompose import tokenspeed_groups

    partial = dict(ready=0, first=1, chunks=[[1, 8], [3, 2]])
    ranks = [dict(rounds=[[1, 1, 2, 0, 0, 0], [2, 2, 3, 1, 0, 0], [3, 3, 4, 1, 0, 0]], requests=[])
             for _ in range(8)]
    ranks[6].update(requests=[partial], rounds=[[1, 1, 2, 0, 8, 1], [2, 2, 3, 1, 0, 0], [3, 3, 4, 1, 2, 1]])
    data = dict(engine="T", ranks=ranks)
    modes, audit = tokenspeed_groups(data, limits=_rank_limits())
    assert modes[5] == {1: "group", 2: "unknown", 3: "group"}
    assert audit["total"] == dict(empty=14, empty_with_demand=0, starts=1, continuations=1, continuation_only=1)
    ranks[0]["rounds"][1][0] = 4
    with pytest.raises(ValueError, match="unaligned"):
        tokenspeed_groups(data, limits=_rank_limits())
