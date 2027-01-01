#!/usr/bin/env python3
"""CPU tests for batch_log.py, on synthetic logs from log_fixtures.py (run with pytest or directly)."""

from __future__ import annotations

import copy
import datetime
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import batch_log  # noqa: E402
from log_fixtures import (batch, finish, finish_acc, gateway_snapshot, lockstep_engine_log, prefix_share_hour,  # noqa: E402
                          request_finished, ts, write_gateway_snapshots, write_prefix_misses_hour, write_prefix_share_hour,
                          write_ttft_parts_hour)
import log_fixtures  # noqa: E402

T = 1_800_000_000.0  # 2027-01-15T08:00:00Z, a whole second


def test_joint_point_reports_profile_bounds_and_excludes_warmup(tmp_path):
    (tmp_path / "aiperf").mkdir()
    (tmp_path / "aiperf/aiperf.log").write_text(
        "PhaseRecordsStats(phase=CreditPhase.PROFILING, phase_index=0, start_ns=1800000000000000000, "
        "sent_end_ns=1800000001000000000, requests_end_ns=1800000002000000000)\n")
    (tmp_path / "server.stderr.log").write_text("".join(
        batch(T + i, "Decode", 0, running_req=1) for i in (-1, 0, 1, 2)))
    marks, rows, _, _ = batch_log.joint_point(tmp_path, "T", 1, 6, .02)
    assert tuple(map(int, marks)) == (1800000000000000000, 1800000001000000000, 1800000002000000000)
    assert [r["t"] for r in rows] == [T, T + 1]


def test_dispatch_exposure_lag_and_partial():
    def row(t, kind="Decode", n=2):
        return dict(ts=t, lines={i: dict(kind=kind, ts=t) for i in range(n)})

    rounds = [row(1, "Mix"), row(2), row(3.1), row(3.3), row(4, n=1), row(5)]
    v = batch_log.dispatch_exposure((2, 5), 2, [(3, 3.5)], [(2, 3.1)], rounds=rounds)
    assert v["coverage"]["complete"] == 3 and v["coverage"]["excluded"] == 2
    assert v["cells"]["prompt", True, True]["long"] == 1
    assert v["cells"]["decode_only", True, False]["slow"] == 1
    assert len(v["stalls"]) == 2


def test_expert_windows_local_stamp():
    line = "INFO 01-15 03:00:00 [worker] Async EPLB rearranged 40/40 layers of m in 2.00 s."
    assert batch_log.expert_windows([line], (T - 1, T), 2027, -18000) == [(T - 2.005, T + 1)]


def test_dispatch_exposure_indexed_controls():
    steps = [dict(dp=d, start=10.0, end=10.2, i=4, gpu_ms=200, dummy=0, ctx_tokens=0, gen_reqs=1)
             for d in (0, 1)]
    v = batch_log.dispatch_exposure((0, 20), 2, [(10.1, 11)], [(15, 16)], steps=steps)
    assert v["controls"]["decode_only", 0] == {"n": 1, "eviction": 1, "move": 0}
    assert v["controls"]["decode_only", 5] == {"n": 1, "eviction": 0, "move": 1}
    assert v["controls"]["decode_only", -5] == {"n": 1, "eviction": 0, "move": 0}


def spread_log() -> list[str]:
    lines = ["\x1b[2m"]  # ANSI noise is stripped by the parser
    # smoke window [T, T+10): 4 requests over ranks 0..3
    lines += [batch(T + 1 + 0.25 * r, "Prefill", r, new_seq=1, new_token=50) for r in range(4)]
    # rep1 [T+10, T+20): rank 0 gets 3, rank 1 gets 5, rank 3 gets 2 sequences; decode lines are ignored
    lines += [batch(T + 10.0, "Prefill", 0, new_seq=3), batch(T + 12.5, "Prefill", 1, new_seq=5),
              batch(T + 19.999, "Prefill", 3, new_seq=2), batch(T + 15, "Decode", 0, running_req=8)]
    # exactly at the end bound: belongs to rep2 [T+20, open end)
    lines += [batch(T + 20.0, "Prefill", 2, new_seq=7), finish(T + 21, "a", 100, 0)]
    lines += [batch(T - 5, "Prefill", 0, new_seq=9)]  # before every window
    return lines


def test_dp_spread_counts_new_sequences_per_rank_and_window() -> None:
    events = batch_log.parse_lines(spread_log())
    windows = [("smoke", T, T + 10), ("rep1", T + 10, T + 20), ("rep2", T + 20, None), ("unset", None, T + 30)]
    counts = batch_log.dp_spread(events, windows)
    assert counts == {"smoke": {0: 1, 1: 1, 2: 1, 3: 1}, "rep1": {0: 3, 1: 5, 3: 2}, "rep2": {2: 7}, "unset": {}}
    assert batch_log.render_dp_spread(counts).splitlines() == [
        "smoke rank0=1 rank1=1 rank2=1 rank3=1 total=4", "rep1 rank0=3 rank1=5 rank3=2 total=10",
        "rep2 rank2=7 total=7", "unset  total=0"]


def test_dp_spread_counts_prefill_rows_not_requests() -> None:
    """#new-seq is a round's extend rows: one request chunked over two Prefill rounds counts twice, and a
    request whose prompt ran in a Mix round (beside decode rows) is not counted (documented, not fixable:
    the lines carry no request id)."""
    lines = [batch(T + 1, "Prefill", 0, new_seq=1, new_token=8192, cached_token=4096),  # request a, chunk 1
             batch(T + 2, "Prefill", 0, new_seq=1, new_token=1808, cached_token=0),     # request a, chunk 2
             batch(T + 3, "Mix", 1, new_seq=1, new_token=505, cached_token=9000, running_req=5)]  # request b
    counts = batch_log.dp_spread(batch_log.parse_lines(lines), [("w", T, T + 10)])
    assert counts == {"w": {0: 2}}


def test_parse_window_bounds() -> None:
    start = ts(T)[:19] + "Z"
    assert batch_log.parse_window(f"rep1={start},{ts(T + 10)[:19]}Z") == ("rep1", T, T + 10)
    assert batch_log.parse_window(f"tail={start}") == ("tail", T, None)
    assert batch_log.parse_window(f"naive={start[:-1]}") == ("naive", T, None)  # no offset: UTC


def test_parse_window_takes_the_epoch_seconds_prefix_share_json_prints() -> None:
    assert batch_log.parse_window(f"w={T},{T + 10.25}") == ("w", T, T + 10.25)
    assert batch_log.parse_window("w=1781234567") == ("w", 1781234567.0, None)
    assert batch_log.parse_window(f"w={T},") == ("w", T, None)
    # ISO 8601 stays as it was, the 8-digit basic date included
    assert batch_log.parse_window("w=20261112,2026-11-12T00:00:10Z") == ("w", 1794441600.0, 1794441610.0)
    assert batch_log.parse_time(" 2026-11-12T00:00:00+00:00 ") == 1794441600.0
    for bad in ("w=soon", "w=12:00"):
        try:
            batch_log.parse_window(bad)
        except ValueError:
            continue
        raise AssertionError(bad)


def test_dp_spread_cli() -> None:
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "server.stderr.log"
        log.write_text("".join(spread_log()))
        iso = lambda t: ts(t)[:19] + "Z"  # noqa: E731
        out = subprocess.run([sys.executable, str(HERE / "batch_log.py"), "dp-spread", str(log),
                              "--window", f"smoke={iso(T)},{iso(T + 10)}", "--window", f"rep1={iso(T + 10)},{iso(T + 20)}"],
                             capture_output=True, text=True, check=True).stdout
        assert out.splitlines() == ["smoke rank0=1 rank1=1 rank2=1 rank3=1 total=4", "rep1 rank0=3 rank1=5 rank3=2 total=10"]


def tokens_log() -> list[str]:
    return [batch(T + 1, "Prefill", 0, new_seq=2, new_token=1000, cached_token=0),
            batch(T + 2, "Prefill", 1, new_seq=1, new_token=200, cached_token=9000),
            batch(T + 2.5, "Mix", 1, new_seq=1, new_token=300, cached_token=0, running_req=4),
            batch(T + 3, "Prefill", 0, new_seq=1, new_token=100, cached_token=5000),
            batch(T + 4, "Decode", 0, running_req=3),
            batch(T + 30, "Prefill", 1, new_seq=4, new_token=7)]  # outside the window


def test_dp_tokens_sums_prefilled_and_cached_tokens_per_rank() -> None:
    tok = batch_log.dp_tokens(batch_log.parse_lines(tokens_log()), [("w", T, T + 10), ("unset", None, T + 10)])
    assert tok == {"w": {0: {"new_seq": 3, "mix_new_seq": 0, "new_token": 1100, "cached_token": 5000,
                             "prefill_lines": 2, "mix_lines": 0, "hit_lines": 1},
                         1: {"new_seq": 1, "mix_new_seq": 1, "new_token": 500, "cached_token": 9000,
                             "prefill_lines": 1, "mix_lines": 1, "hit_lines": 1}},
                   "unset": {}}
    out = batch_log.render_dp_tokens({"w": tok["w"]}, {"w": 4}).splitlines()
    assert out[0] == ("w rank0 new_seq=3 mix_new_seq=0 prefilled=1100 cached=5000 cached_share=0.820 "
                      "prefill_lines=2 mix_lines=0 hit_lines=1")
    assert out[-1] == ("w all new_seq=4 mix_new_seq=1 prefilled=1600 cached=14000 cached_share=0.897 "
                       "prefill_lines=3 mix_lines=1 hit_lines=2 requests=4 prefilled_per_request=400 "
                       "cached_per_request=3500")


def test_dp_spread_tokens_cli() -> None:

    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "server.stderr.log"
        log.write_text("".join(tokens_log()))
        iso = lambda t: ts(t)[:19] + "Z"  # noqa: E731
        cmd = [sys.executable, str(HERE / "batch_log.py"), "dp-spread", str(log), "--window", f"w={iso(T)},{iso(T + 10)}"]
        out = subprocess.run(cmd + ["--tokens", "--requests", "w=4"], capture_output=True, text=True, check=True).stdout
        lines = out.splitlines()
        assert lines[0] == "w rank0=3 rank1=1 total=4" and len(lines) == 4
        assert lines[-1].startswith("w all new_seq=4 mix_new_seq=1 prefilled=1600 cached=14000")
        assert lines[-1].endswith("requests=4 prefilled_per_request=400 cached_per_request=3500")
        js = json.loads(subprocess.run(cmd + ["--tokens", "--json"], capture_output=True, text=True, check=True).stdout)
        assert js["spread"] == {"w": {"0": 3, "1": 1}} and js["tokens"]["w"]["1"]["mix_new_seq"] == 1
        assert js["requests"] == {}
        p = subprocess.run(cmd + ["--requests", "w=4"], capture_output=True, text=True)
        assert p.returncode == 2 and "--requests needs --tokens" in p.stderr
        p = subprocess.run(cmd + ["--tokens", "--requests", "x=4"], capture_output=True, text=True)
        assert p.returncode == 2 and "NAME=N for a --window NAME" in p.stderr


def prefill_log() -> list[str]:
    """Two prefill points: p1 = 2 requests of 1000 tokens on 2 DP ranks, chunk size 512 (valid);
    p2 = 1 request of 1000 tokens with a prefix-cache hit (cache_tokens=200, invalid)."""
    lines = []
    for r in (0, 1):  # p1: per rank 512 + 488 tokens, chunk 0.1 s, final step 0.05 s
        lines += [batch(T + 1.0 + 0.01 * r, "Prefill", r, new_seq=1, new_token=512),
                  batch(T + 1.1 + 0.01 * r, "Prefill", r, new_seq=0, new_token=488)]
    lines += [finish(T + 1.16, "a", 1000, 0, out=1), finish(T + 1.15, "b", 1000, 0, out=1)]
    lines += [batch(T + 5.0, "Prefill", 0, new_seq=1, new_token=800), batch(T + 5.2, "Decode", 0),
              finish(T + 5.25, "c", 1000, 200, out=1)]
    return lines


def test_prefill_point_ranks_validity_chunk_cost_and_tail() -> None:
    events = batch_log.parse_lines(prefill_log())
    p1 = batch_log.prefill_point(events, 1000, 2, T, T + 4)
    assert p1["valid"] and p1["requeststats_cache_tokens"] == [0] and p1["prefill_tokens_total"] == 2000
    r0 = p1["ranks"]["0"]
    assert (r0["chunks"], r0["prefill_tokens"], r0["requests_by_tokens"]) == (2, 1000, 1.0)
    assert round(r0["chunk_time_median_s"], 6) == 0.1 and r0["chunk_time_source"] == "prefill->prefill line gaps"
    assert round(r0["prefill_span_s"], 6) == 0.2 and round(p1["server_tok_per_s_all_ranks"]) == 10000  # 2000 tokens over the longest rank span
    p2 = batch_log.prefill_point(events, 1000, 1, T + 4, T + 10)
    assert not p2["valid"] and p2["requeststats_cache_tokens"] == [200] and not p2["prefill_tokens_ok"]
    assert p2["ranks"]["0"]["chunk_time_source"] == "prefill->any next line gaps"
    cc = batch_log.chunk_cost([p1, p2])
    assert [(c["chunk_tokens"], c["completes_request"], c["n"], round(c["median_ms"], 3)) for c in cc] == [
        (512, "intermediate", 2, 100.0)]
    tl = batch_log.tail({"p1": p1, "p2": p2})
    assert [(r["point"], r["tail_tokens"], round(r["final_step_ms"], 3)) for r in tl["rows"]] == [("p1", [488], 50.0)]


def test_prefill_cli_with_matrix_benchmark_json() -> None:
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "server.stderr.log"
        log.write_text("".join(prefill_log()))
        iso = lambda t: ts(t)[:19] + "Z"  # noqa: E731
        bj = Path(d) / "benchmark.json"
        bj.write_text(json.dumps({"prompt_tokens": 1000, "results": [
            {"phase": "measured-1-c2", "concurrency": 2, "output_dir": d, "started_at": iso(T), "finished_at": iso(T + 4)},
            {"phase": "measured-1-c1", "concurrency": 1, "output_dir": d, "started_at": iso(T + 4), "finished_at": iso(T + 10)}]}))
        out = Path(d) / "prefill.json"
        p = subprocess.run([sys.executable, str(HERE / "batch_log.py"), "prefill", str(log), "--benchmark-json", str(bj),
                            "--chunk-cost", "--tail", "--out-json", str(out)], capture_output=True, text=True)
        assert p.returncode == 3, p.stderr  # one invalid point
        res = json.loads(out.read_text())
        assert {k: v["valid"] for k, v in res["points"].items()} == {"measured-1-c2": True, "measured-1-c1": False}
        assert "| measured-1-c2 | 1000 | 2 | True | [0] |" in p.stdout


def test_prefill_validity_from_prefill_lines_without_requeststats() -> None:
    """A server without RequestStats lines (TokenSpeed e8fd096e) is checked from the Prefill lines'
    #cached-token; batching = steps, present_max and the step sequence."""
    lines = [batch(T + 1.0, "Prefill", 0, new_seq=2, new_token=8192, running_req=2, queue_req=6),
             batch(T + 1.5, "Prefill", 0, new_seq=2, new_token=7808, cached_token=0, running_req=2, queue_req=4),
             batch(T + 2.0, "Decode", 0, running_req=8),
             batch(T + 12.0, "Prefill", 0, new_seq=1, new_token=4000, cached_token=96, running_req=1)]
    events = batch_log.parse_lines(lines)
    c8 = batch_log.prefill_point(events, 8000, 2, T, T + 10)
    assert (c8["valid"], c8["validity_source"], c8["cache_tokens"], c8["requeststats_n"]) == (True, "prefill-lines", [0], 0)
    assert (c8["steps"], c8["present_max"], c8["steps_seq"]) == (2, 8, ["2/8192", "2/7808"])
    c1 = batch_log.prefill_point(events, 4000, 1, T + 10, T + 20)
    assert (c1["valid"], c1["validity_source"], c1["cache_tokens"], c1["prefill_lines_cached_token_sum"]) == (
        False, "prefill-lines", [96], 96)
    assert (c1["prefill_tokens_ok"], c1["present_max"]) == (True, 1)
    empty = batch_log.prefill_point(events, 8000, 1, T + 30, T + 40)
    assert (empty["valid"], empty["validity_source"], empty["steps"]) == (False, "none", 0)
    # RequestStats present -> they decide (a cached prefix in RequestStats invalidates despite clean lines)
    rs = batch_log.prefill_point(batch_log.parse_lines(lines + [finish(T + 3, "a", 8000, 0, out=1), finish(T + 3.1, "b", 8000, 0, out=1)]),
                                 8000, 2, T, T + 10)
    assert (rs["valid"], rs["validity_source"]) == (True, "requeststats")
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "server.stderr.log"
        log.write_text("".join(lines))
        iso = lambda t: ts(t)[:19] + "Z"  # noqa: E731
        out = Path(d) / "p.json"
        p = subprocess.run([sys.executable, str(HERE / "batch_log.py"), "prefill", str(log), "--window", f"c8={iso(T)},{iso(T + 10)}",
                            "--prompt-tokens", "8000", "--requests", "2", "--out-json", str(out)], capture_output=True, text=True)
        assert p.returncode == 0, p.stderr
        assert "| c8 | 8000 | 2 | True | [0] | prefill-lines | 2 | 8 | 2/8192 2/7808 |" in p.stdout
        assert json.loads(out.read_text())["points"]["c8"]["validity_source"] == "prefill-lines"


def test_prefill_cli_matrix_phases_repeated_across_concurrencies() -> None:
    """The matrix names phases measured-1.. for every concurrency; each result must stay its own point."""
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "server.stderr.log"
        log.write_text("".join(prefill_log()))
        iso = lambda t: ts(t)[:19] + "Z"  # noqa: E731
        bj = Path(d) / "benchmark.json"
        bj.write_text(json.dumps({"prompt_tokens": 1000, "results": [
            {"phase": "measured-1", "concurrency": 2, "output_dir": d, "started_at": iso(T), "finished_at": iso(T + 4)},
            {"phase": "measured-1", "concurrency": 1, "output_dir": d, "started_at": iso(T + 4), "finished_at": iso(T + 10)}]}))
        out = Path(d) / "prefill.json"
        p = subprocess.run([sys.executable, str(HERE / "batch_log.py"), "prefill", str(log), "--benchmark-json", str(bj),
                            "--out-json", str(out)], capture_output=True, text=True)
        assert p.returncode == 3, p.stderr
        res = json.loads(out.read_text())["points"]
        assert {k: (v["requests"], v["valid"]) for k, v in res.items()} == {"measured-1/c2": (2, True), "measured-1/c1": (1, False)}


def test_finish_line_with_accept_num_tokens_avg() -> None:
    """Both finish-line forms are kind Finish; the acceptance-only form carries stats {"acc_len": X}."""
    ev = batch_log.parse_line("[ts] 2026-11-27T20:28:40.369866Z  INFO ts_control::output: Req: abc-01 Finish! "
                              "Accept_num_tokens_avg: 3.48\n")
    assert ev["kind"] == "Finish" and ev["rid"] == "abc-01" and ev["stats"] == {"acc_len": 3.48}
    ev = batch_log.parse_line("[ts] 2026-11-27T20:28:40.369866Z  INFO ts_control::output: Req: x Finish! "
                              "Accept_num_tokens_avg: 0\n")
    assert ev["stats"] == {"acc_len": 0}
    e = batch_log.parse_line(finish_acc(T, "cmpl-ab-01", 5.544444444444444))
    assert (e["kind"], e["rid"], round(e["stats"]["acc_len"], 4)) == ("Finish", "cmpl-ab-01", 5.5444)
    assert batch_log.parse_line(finish(T, "x", 10, 0))["stats"]["prompt_tokens"] == 10


def test_line_gaps_per_rank_with_log_timestamps() -> None:
    lines = [batch(T, "Prefill", 0, new_token=4096), batch(T + 0.1, "Prefill", 1, new_token=4096),
             batch(T + 0.2, "Prefill", 0, new_token=4096),  # rank 0: 0.2 s, below threshold
             finish(T + 1.0, "a", 4096, 0), finish_acc(T + 1.1, "b", 3.5),  # not batch lines
             batch(T + 1.6, "Decode", 1, running_req=1),  # rank 1: 1.5 s after its Prefill line
             batch(T + 1.7, "Decode", 0, running_req=1)]  # rank 0: 1.5 s
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "measured-1-c2.log"
        log.write_text("".join(lines))
        gaps = batch_log.line_gaps([str(log)], 1.0)
        assert batch_log.line_gaps([str(log)], 2.0) == []
        cli = subprocess.run([sys.executable, str(HERE / "batch_log.py"), "line-gaps", "1.0", str(log)],
                             capture_output=True, text=True, check=True).stdout.splitlines()
    assert [(g["rank"], g["from_kind"], g["to_kind"]) for g in gaps] == [(1, "Prefill", "Decode"), (0, "Prefill", "Decode")]
    assert gaps[0]["from_utc"] == ts(T + 0.1) and gaps[0]["to_utc"] == ts(T + 1.6)
    assert abs(gaps[1]["gap_s"] - 1.5) < 1e-6
    assert batch_log.line_gap_lines(gaps)[0] == f"measured-1-c2.log rank 1 Prefill -> Decode {ts(T + 0.1)} -> {ts(T + 1.6)} 1.50s"
    assert cli == batch_log.line_gap_lines(gaps)


def test_line_gaps_window_and_summary() -> None:
    """--window keeps the gaps whose two lines lie in it; --summary counts and sums them per rank and threshold."""
    lines = [batch(T, "Mix", 0, new_token=4096), batch(T + 3.0, "Mix", 0, new_token=4096),  # rank 0: 3 s
             batch(T + 0.5, "Mix", 1, new_token=4096), batch(T + 6.5, "Decode", 1, running_req=1),  # rank 1: 6 s
             batch(T + 20.0, "Mix", 0, new_token=4096)]  # rank 0: 17 s, its second line after the window
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "server.stderr.log"
        log.write_text("".join(lines))
        gaps = batch_log.line_gaps([str(log)], 2.0)
        kept = batch_log.line_gaps_in_window(gaps, T, T + 10.0)
        assert [(g["rank"], round(g["gap_s"], 3)) for g in kept] == [(0, 3.0), (1, 6.0)]
        summary = batch_log.line_gaps_summary(kept, [2.0, 5.0])
        assert summary["server.stderr.log rank 0"][">=5s"] == {"n": 0, "sum_s": 0}
        assert summary["server.stderr.log rank 1"][">=5s"]["n"] == 1
        assert abs(summary["server.stderr.log rank 1"][">=2s"]["sum_s"] - 6.0) < 1e-6
        out = Path(d) / "gaps.json"
        cli = subprocess.run([sys.executable, str(HERE / "batch_log.py"), "line-gaps", "2.0", str(log), "--window",
                              f"{ts(T)},{ts(T + 10.0)}", "--summary", "2,5", "--out-json", str(out)],
                             capture_output=True, text=True, check=True).stdout.splitlines()
        assert cli[-1] == "summary server.stderr.log rank 1 >=2s: n=1 sum=6.0s >=5s: n=1 sum=6.0s"
        assert json.loads(out.read_text())["summary"] == json.loads(json.dumps(summary))
        # without --summary the JSON stays the gap list; a window without END and a summary threshold below
        # THRESHOLD_S are usage errors
        subprocess.run([sys.executable, str(HERE / "batch_log.py"), "line-gaps", "2.0", str(log), "--window",
                        f"{ts(T)},{ts(T + 10.0)}", "--out-json", str(out)], capture_output=True, check=True)
        assert [g["gap_s"] for g in json.loads(out.read_text())] == [g["gap_s"] for g in kept]
        for bad in (["--window", ts(T)], ["--summary", "1,5"]):
            p = subprocess.run([sys.executable, str(HERE / "batch_log.py"), "line-gaps", "2.0", str(log), *bad],
                               capture_output=True, text=True)
            assert p.returncode == 2 and "error:" in p.stderr, (bad, p.stderr)


def test_line_gaps_summary_names_every_rank_of_the_window_with_no_gap_as_zero() -> None:
    """r9-c384's profile had no gap above 1 s on any rank and line-gaps --window --summary printed no summary at all:
    each rank with batch lines in the window now has its row (n=0) after the ranks with gaps, in log then rank order;
    a rank with no line in the window has none."""
    lines = [batch(T + 0.1 * i, "Mix", r, new_token=4096) for i in range(20) for r in (0, 1, 2)]
    lines += [batch(T + 5.0, "Mix", 1, new_token=4096),  # rank 1: 3.1 s
              batch(T + 30.0, "Mix", 3, new_token=4096)]  # rank 3: after the window
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "server.stderr.log"
        log.write_text("".join(lines))
        out = Path(d) / "gaps.json"
        cmd = [sys.executable, str(HERE / "batch_log.py"), "line-gaps", "1.0", str(log), "--window",
               f"{ts(T)},{ts(T + 10.0)}", "--summary", "1,3", "--out-json", str(out)]
        cli = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.splitlines()
        assert cli[1:] == ["summary server.stderr.log rank 1 >=1s: n=1 sum=3.1s >=3s: n=1 sum=3.1s",
                           "summary server.stderr.log rank 0 >=1s: n=0 sum=0.0s >=3s: n=0 sum=0.0s",
                           "summary server.stderr.log rank 2 >=1s: n=0 sum=0.0s >=3s: n=0 sum=0.0s"], cli
        assert list(json.loads(out.read_text())["summary"]) == [
            "server.stderr.log rank 1", "server.stderr.log rank 0", "server.stderr.log rank 2"]
        cmd[3] = "4.0"  # no gap passes: every rank of the window is still a row
        cmd[cmd.index("1,3")] = "4"
        cli = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.splitlines()
        assert cli == ["", "summary server.stderr.log rank 0 >=4s: n=0 sum=0.0s",
                       "summary server.stderr.log rank 1 >=4s: n=0 sum=0.0s",
                       "summary server.stderr.log rank 2 >=4s: n=0 sum=0.0s"], cli


def test_line_gaps_warns_on_a_log_without_batch_lines() -> None:
    """A log with no batch line (only Finish and other lines) gives an empty gap list and a stderr warning naming it,
    exit 0; a log with batch lines beside it gets no warning and its stdout is unchanged."""
    empty = [finish(T, "a", 4096, 0), "INFO server started\n", finish_acc(T + 5.0, "b", 3.5)]
    full = [batch(T, "Prefill", 0, new_token=4096), batch(T + 1.5, "Decode", 0, running_req=1)]
    with tempfile.TemporaryDirectory() as d:
        log, ok = Path(d) / "no-batch.log", Path(d) / "server.stderr.log"
        log.write_text("".join(empty))
        ok.write_text("".join(full))
        counts = {}
        assert batch_log.line_gaps([str(log), str(ok)], 1.0, counts=counts) != []
        assert counts == {str(log): 0, str(ok): 2}
        cmd = [sys.executable, str(HERE / "batch_log.py"), "line-gaps", "1.0"]
        p = subprocess.run(cmd + [str(log)], capture_output=True, text=True)
        assert (p.returncode, p.stdout) == (0, "\n")
        assert "warning: no batch line" in p.stderr and str(log) in p.stderr, p.stderr
        p = subprocess.run(cmd + [str(ok)], capture_output=True, text=True)
        assert (p.returncode, p.stderr) == (0, "")
        assert p.stdout == f"server.stderr.log rank 0 Prefill -> Decode {ts(T)} -> {ts(T + 1.5)} 1.50s\n"
        p = subprocess.run(cmd + [str(log), str(ok)], capture_output=True, text=True)
        assert p.stderr.count("warning:") == 1 and str(log) in p.stderr and str(ok) not in p.stderr


def test_acceptance_by_rid_from_both_finish_line_forms() -> None:
    """One reader for both forms: Accept_num_tokens_avg (0 included: no verify step) and RequestStats acc_len (None
    without speculative decoding gives no value)."""
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "server.log"
        log.write_text(finish_acc(T, "r1", 4.5) + finish(T + 1, "r2", 10, 0, acc=3.25) + finish(T + 2, "r3", 10, 0)
                       + finish_acc(T + 3, "r4", 0))
        assert batch_log.acceptance_by_rid([str(log)]) == {"r1": 4.5, "r2": 3.25, "r4": 0.0}


def engine_log(seed: int = 7, rounds: int = 6000) -> list[str]:
    """One rank as the engine logs it (log_fixtures.lockstep_engine_log with one rank and no jitter): a Prefill line
    per prefill round (15% of rounds), a Decode line only on a decode round whose count is a multiple of 40."""
    return lockstep_engine_log(T, rounds=rounds, ranks=1, seed=seed, p_prefill=0.15, gen=100.0, jitter=0.0)[0]


def test_interval_fit_recovers_round_costs_from_counted_decode_lines() -> None:
    events = batch_log.parse_lines(engine_log())
    f = batch_log.interval_fit(events, T - 1, T + 1e6, interval=40, lockstep=False)
    c = f["coef_s"]
    assert abs(c["fixed_per_round"] - 0.060) < 0.006, c
    assert abs(c["per_request"] - 0.020) < 0.004, c
    assert abs(c["per_new_token"] - 25e-6) < 2e-6, c
    assert abs(c["per_cached_token"] - 100e-9) < 20e-9, c
    assert abs(c["decode_round"] + 10 * c["decode_per_running"] - 0.030) < 0.002, c
    assert f["r2"] > 0.99


def test_round_pairing_keeps_the_ranks_in_phase_after_a_lone_line() -> None:
    """r3-tk-flaky: rank 1 writes a lone line, then both ranks write each round with one timestamp, 4-12 ms apart (the
    step proxy's fake), under the 20 ms tolerance. The greedy pairing put rank 1's lone line with rank 0's first round
    and every later round's rank 1 with the next round's rank 0, out of phase to the end; PAIRING_RULE keeps
    the lone line alone and every round whole. Ranks dispatching a round within a millisecond, rounds longer than the
    tolerance (TokenSpeed's), pair as before."""
    line = lambda t, r, kind="Decode", n=0: {"ts": t, "dp_rank": r, "kind": kind, "new_token": n}  # noqa: E731
    starts = [0.012 + 0.008 * k for k in range(20)]
    lines = [line(0.0, 1, "Prefill", 44)] + [line(t, r) for t in starts for r in (0, 1)]
    rounds = batch_log.prefill_round_clusters(lines, 0.02)
    assert [(ts, sorted(by)) for ts, by, _ in rounds] == [(0.0, [1])] + [(t, [0, 1]) for t in starts]
    assert all(len({e["ts"] for e in by.values()}) == 1 for _, by, _ in rounds)
    timed = batch_log.dp_rounds(lines, 0.02, lag=0)
    assert [round(r["ms"], 6) for r in timed[1:-1]] == [8.0] * 19
    served = [line(0.05 * k + 0.0004 * r, r, "Mix" if k % 3 else "Decode", 100 * r) for k in range(10) for r in range(4)]
    assert [sorted(by) for _, by, _ in batch_log.prefill_round_clusters(served, 0.02)] == [[0, 1, 2, 3]] * 10


def test_round_sizes_and_gap_envelope() -> None:
    events = batch_log.parse_lines(engine_log(rounds=2000))
    rounds = batch_log.prefill_rounds(events, T - 1, T + 1e6)
    z = batch_log.round_sizes(rounds)["0"]
    assert z["budget"] == 8192 and 0 < z["share_full_budget"] < 1
    env = batch_log.gap_envelope(rounds)
    small = [b for b in env if b["lo"] == 1][0]
    # a 200-token round alone costs 60 + 20 + 5 ms plus any cached-token time; gaps only add decode rounds
    assert 85 <= small["p10_ms"] < small["median_ms"]


def test_interval_fit_single_rank_is_not_valid() -> None:
    f = batch_log.interval_fit(batch_log.parse_lines(engine_log()), T - 1, T + 1e6, interval=40)
    assert not f["valid"] and not f["lockstep"] and "1 rank(s)" in f["invalid_reasons"][0]


def _check_lockstep(interval: int, lag: int = 0) -> None:
    lines, truth = lockstep_engine_log(T, rounds=8000, interval=interval, lag=lag)
    events = batch_log.parse_lines(lines)
    end = max(e["ts"] for e in events) + 1
    f = batch_log.interval_fit(events, T - 1, end, interval=interval)
    c = f["coef_s"]
    assert f["valid"], f["invalid_reasons"]
    assert f["lockstep"] and f["r2"] > 0.99 and f["count_conflicts"] == 0 and f["dropped_by_trim"] <= 0.1 * f["n"]
    assert abs(c["fixed_per_round"] + c["per_request"] - 0.080) < 0.004, c
    assert abs(c["per_new_token"] - 25e-6) < 2e-6 and abs(c["per_cached_token"] - 100e-9) < 20e-9, c
    assert abs(c["decode_round"] + 10 * c["decode_per_running"] - 0.030) < 0.002, c
    for r, t in truth.items():
        s = f["split"][str(r)]
        assert s["time_s"] > 0.9 * t["span_s"]  # the kept intervals; shares of their time against the truth's
        for got, want in ((sum(s["prefill_s"].values()), t["prefill_s"]), (s["peer_wait_s"], t["peer_wait_s"]),
                          (s["decode_s"], t["decode_s"])):
            assert abs(got / s["time_s"] - want / t["span_s"]) < 0.01, (s, t)
        assert all(a < b for a, b in f["kept_spans"][str(r)])


def test_interval_fit_splits_dp_ranks_into_own_prefill_peer_wait_and_decode() -> None:
    """Two attention-DP ranks in lockstep at decode log interval 40: the fit recovers the round costs and each rank's
    own prefill, peer-wait and decode shares within 1 point of the generator's truth, and is valid."""
    _check_lockstep(40)


def test_interval_fit_at_interval_one_is_exact_per_round() -> None:
    """Every decode round logged: two consecutive Decode lines enclose the own prefill rounds and one round (k = p+1),
    the round opening the interval being a peer's prefill round when one ran in it. The lines are written as
    TokenSpeed's overlap scheduler writes them (one round early, ROUND_LAG), so each interval is timed by dp_rounds;
    the line-to-line gaps of the same log (the fit before the lag) fail the fit."""
    _check_lockstep(1, lag=1)
    lines, _ = lockstep_engine_log(T, rounds=8000, interval=1, lag=1)
    events = batch_log.parse_lines(lines)
    end = max(e["ts"] for e in events) + 1
    f = batch_log.interval_fit(events, T - 1, end, interval=1)
    assert f["round_lag"] == 1 and "round_lag" not in batch_log.interval_fit(events, T - 1, end, interval=40)
    unlagged = batch_log.interval_fit(events, T - 1, end, interval=1, lag=0)
    assert f["valid"] and not unlagged["valid"], unlagged["invalid_reasons"]
    assert any("kept intervals cover" in why for why in unlagged["invalid_reasons"])


def test_interval_fit_and_round_sizes_cli() -> None:
    lines, _ = lockstep_engine_log(T, rounds=3000)
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "server.log"
        log.write_text("".join(lines))
        ev = batch_log.parse_lines(lines)
        iso = lambda t: datetime.datetime.fromtimestamp(t, datetime.timezone.utc).isoformat()  # noqa: E731
        w = f"w={iso(T)},{iso(max(e['ts'] for e in ev) + 0.1)}"
        p = subprocess.run([sys.executable, str(HERE / "batch_log.py"), "interval-fit", str(log), "--window", w,
                            "--out-json", str(Path(d) / "f.json")], capture_output=True, text=True, check=True)
        assert "valid True" in p.stdout and "peer-wait" in p.stdout
        p = subprocess.run([sys.executable, str(HERE / "batch_log.py"), "round-sizes", str(log), "--window", w],
                           capture_output=True, text=True, check=True)
        assert "rank1: rounds=" in p.stdout and "gap #new-token [8192," in p.stdout
        two = subprocess.run([sys.executable, str(HERE / "batch_log.py"), "round-sizes", str(log), "--window", w,
                              "--window", w.replace("w=", "v=")], capture_output=True, text=True)
        assert two.returncode == 2 and "one window a call" in two.stderr and two.stdout == ""


def _decode_pages(t, rank, run, a, c, total=100, queue=0):
    return batch(t, "Decode", rank, running_req=run, queue_req=queue).replace(
        ", gen throughput", f", #pages(active/cached/total): {a}/{c}/{total}, page ratio: 0.00, gen throughput")


def test_pressure_counts_kinds_slots_queue_and_kv_per_rank() -> None:
    """Line counts by kind, running from Decode lines, queue over every line, KV peaks."""
    lines = [batch(T + 1, "Prefill", 0, new_seq=1, running_req=3, queue_req=2), _decode_pages(T + 2, 0, 4, 10, 30),
             _decode_pages(T + 3, 0, 6, 20, 30), batch(T + 4, "Mix", 1, new_seq=1, running_req=5),
             _decode_pages(T + 5, 1, 5, 50, 0), _decode_pages(T + 50, 0, 60, 99, 1)]  # the last outside the window
    res = batch_log.pressure(batch_log.parse_lines(lines), [("w", T, T + 10)])["w"]["ranks"]
    assert res[0]["lines"] == {"Prefill": 1, "Mix": 0, "Decode": 2}
    assert res[0]["running"] == {"median": 5, "max": 6} and res[0]["rows_max"] == 6
    assert res[0]["queue"]["max"] == 2 and abs(res[0]["queue"]["share_gt0"] - 1 / 3) < 1e-9
    kv = res[0]["kv"]
    assert (kv["active_max"], kv["held_max"], kv["pages_total"]) == (20, 50, 100)
    assert kv["active_share_max"] == 0.2 and kv["held_share_max"] == 0.5
    assert kv["held_max_utc"] == ts(T + 3)
    assert res[1]["lines"] == {"Prefill": 0, "Mix": 1, "Decode": 1} and res[1]["kv"]["active_share_median"] == 0.5
    assert res[1]["mix_decode_rows"] == {"median": 4, "max": 4}


def test_pressure_kv_percentiles_and_pool_tokens_against_another_pool() -> None:
    """The KV shares' median and 99th percentile over Decode lines; with pool_tokens the peaks as tokens, and with
    other_pool_tokens the held and active tokens over that pool (0 when never above), the share of lines above it
    and the first such line."""
    lines = [_decode_pages(T + 1 + i, 0, 4, 10 + i, 20 + 2 * i) for i in range(11)]  # held 30 to 60 of 100, in steps of 3
    res = batch_log.pressure(batch_log.parse_lines(lines), [("w", T, T + 20)])["w"]["ranks"][0]["kv"]
    assert "tokens" not in res
    assert abs(res["held_share_median"] - 0.45) < 1e-12 and abs(res["held_share_p99"] - 0.597) < 1e-12
    assert abs(res["active_share_p99"] - 0.199) < 1e-12
    kv = batch_log.pressure(batch_log.parse_lines(lines), [("w", T, T + 20)], pool_tokens=1000,
                            other_pool_tokens=500)["w"]["ranks"][0]["kv"]
    tok = kv["tokens"]
    assert (tok["pool"], tok["active_max"], tok["held_max"], tok["held_p99"]) == (1000, 200, 600, 597)
    assert (tok["other_pool"], tok["held_over_other_max"], tok["held_over_other_p99"]) == (500, 100, 97)
    assert tok["active_over_other_max"] == 0 and tok["active_over_other_p99"] == 0
    # held 51, 54, 57, 60 % of 1000 tokens exceed 500: 4 of 11 lines, the first at T + 8
    assert abs(tok["held_over_other_lines_share"] - 4 / 11) < 1e-12 and tok["held_over_other_first_utc"] == ts(T + 8)
    table = batch_log.render_pressure(batch_log.pressure(
        batch_log.parse_lines(lines), [("w", T, T + 20)], pool_tokens=1000, other_pool_tokens=2000))
    assert "| w | 0 | 1000 | 200 / 199 | 600 / 597 | 2000 | 0 / 0 | 0 | 0.0000 | - |" in table


def test_pressure_mix_decode_rows_slots_and_full_budget_rounds() -> None:
    """Decode rows per Mix line, rows and queue maxima, and full-budget round times (two
    consecutive extend lines both at the budget; the next line's kind does not matter)."""
    lines = [batch(T + 0.00, "Mix", 0, new_seq=1, new_token=8000, running_req=33, queue_req=2),
             batch(T + 0.05, "Mix", 0, new_seq=1, new_token=7000, running_req=31, queue_req=5),
             batch(T + 0.10, "Prefill", 0, new_seq=2, new_token=8192, running_req=2),
             batch(T + 0.30, "Mix", 0, new_seq=1, new_token=100, running_req=10),
             batch(T + 0.50, "Decode", 0, running_req=12),
             _decode_pages(T + 0.90, 0, 12, 10, 30)]
    events = batch_log.parse_lines(lines)
    r = batch_log.pressure(events, [("w", T, T + 10)])["w"]["ranks"][0]
    assert r["lines"] == {"Prefill": 1, "Mix": 3, "Decode": 2}
    assert r["mix_decode_rows"] == {"median": 30, "max": 32}
    assert r["rows_max"] == 33 and r["queue"]["max"] == 5 and r["running"] == {"median": 12, "max": 12}
    assert r["kv"]["active_share_max"] == 0.1 and r["kv"]["held_share_max"] == 0.4
    # default budget: the largest #new-token (8192): no two consecutive lines at it
    assert r["full_budget"]["budget"] == 8192 and r["full_budget"]["mix"]["n"] == 0
    full = batch_log.pressure(events, [("w", T, T + 10)], budget=7000)["w"]["ranks"][0]["full_budget"]
    assert full["mix"]["n"] == 2 and abs(full["mix"]["median_ms"] - 50.0) < 0.5  # Mix 8000 -> Mix 7000 -> Prefill 8192
    assert full["prefill"]["n"] == 0  # the Prefill line's next line carries 100 tokens


def test_pressure_retractions_and_request_prefix_cache_tokens_per_window() -> None:
    """Scheduler retraction lines (spdlog, local time) and ts_request_finished lines carry no DP rank: per window."""
    spd = lambda t, msg: f"[{datetime.datetime.fromtimestamp(t).strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]}] [info] {msg}\n"  # noqa: E731
    lines = [spd(T + 1, "[Scheduler] retract: suspended request a (5000 tokens) with its image"),
             spd(T + 2, "[Scheduler] forced retraction of request b refused: its image does not fit"),
             spd(T + 12, "[Scheduler] retract: suspended request c (10 tokens) with its image"),
             request_finished(T + 3, "x", 1000, 600), request_finished(T + 4, "y", 3000, 0),
             request_finished(T + 13, "z", 50, 50),
             batch(T + 5, "Decode", 0, running_req=1)]
    assert [e["kind"] for e in batch_log.parse_lines(lines)] == ["Decode"]  # other modes do not see them
    res = batch_log.pressure(batch_log.parse_lines(lines), [("w", T, T + 10), ("v", T + 10, None)],
                             batch_log.pressure_events(lines))
    w, v = res["w"]["all"], res["v"]["all"]
    assert (w["retract"], w["retract_refused"], w["requests_finished"]) == (1, 1, 2)
    assert (w["prompt_tokens"], w["cached_tokens"], w["new_tokens"], w["cached_share"]) == (4000, 600, 3400, 0.15)
    assert (v["retract"], v["requests_finished"], v["cached_share"]) == (1, 1, 1.0) and v["new_tokens"] == 0
    assert res["v"]["ranks"] == {}


def test_request_lines_reads_accepted_and_finished_lines_with_their_rank_when_named() -> None:
    """ts-control's request lines (output.rs): rid, fields, finish reason; the DP rank only where a line names it."""
    acc = (f"[ts] \x1b[2m{ts(T)}\x1b[0m  INFO ts_control::output: event=ts_request_accepted \x1b[3mrid\x1b[0m=\"a-1\" "
           "role=Plain session_id=\"s\" input_tokens=900 max_new_tokens=16\n")
    fin = (f"[ts] {ts(T + 1)}  INFO ts_control::output: event=ts_request_finished rid=\"a-1\" role=Plain dp_rank=3 "
           "prompt_tokens=900 completion_tokens=16 finish_reason=\"abort\" abort_reason=\"x\" cached_tokens=512\n")
    other = f"[ts] {ts(T + 2)}  INFO ts_control::output: Req: a-1 Finish! Accept_num_tokens_avg: 3.0\n"
    got = batch_log.request_lines([acc, other, fin, batch(T + 3, "Decode", 1, running_req=1)])
    assert got == [{"ts": T, "kind": "accepted", "rid": "a-1", "dp_rank": None, "input_tokens": 900,
                    "max_new_tokens": 16},
                   {"ts": T + 1, "kind": "finished", "rid": "a-1", "dp_rank": 3, "finish_reason": "abort",
                    "prompt_tokens": 900, "completion_tokens": 16, "cached_tokens": 512}]


def test_membership_gap_summary_and_observer_timestamps(tmp_path):
    export = tmp_path / "profile_export.jsonl"
    export.write_text(json.dumps(dict(metadata=dict(request_start_ns=1234567890123456789, was_cancelled=True),
                                      metrics=dict(inter_chunk_latency=dict(value=[2, 4]),
                                                   inter_token_latency=dict(value=1.5)))))
    default, = batch_log.aiperf_request_records(export, work=True)
    summary, = batch_log.aiperf_request_records(export, work=True, gap_summary=True)
    observer, = batch_log._iter_aiperf_request_records(export, work=True, timestamps=True)
    assert default["cancelled"] and "gaps" not in default and "start_ns" not in default
    assert summary == dict(default, gaps=2, gap_sum=6, itl_ms=1.5)
    assert observer == dict(default, start_ns=1234567890123456789, end_ns=None)


def test_vllm_observer_rejects_unterminated_close(tmp_path):
    import collections
    import pytest
    path = tmp_path / "events-0-9.jsonl"
    fields = dict(v=1, role="worker", pid=9, dp=0, dropped=0, wall_ns=10**18)
    opened = dict(fields, phase="open", seq=1, mono_ns=10)
    closed = dict(fields, phase="close", seq=2, mono_ns=11, live=0, batches=0, ready=0, intake=0,
                  active=False, missing_timers=0, windows=0, pending=[])
    path.write_text(json.dumps(opened) + "\n" + json.dumps(closed))
    with pytest.raises(ValueError, match="partial line"):
        list(batch_log._observer_events(path, 0, "worker", collections.Counter()))


def _ts_fixture(point):
    import sqlite3
    from contextlib import closing
    root, target = point / "aiperf", point / "events"
    root.mkdir()
    target.mkdir()
    ns = 10**9
    (root / "aiperf.log").write_text("PhaseRecordsStats(phase=CreditPhase.PROFILING, start_ns=10000000000, "
                                     "sent_end_ns=14500000000, requests_end_ns=16000000000)\n")
    phases = dict(warmup=dict(start_ns=7*ns, end_ns=9*ns), profiling=dict(start_ns=10*ns, end_ns=16*ns))
    metrics = dict(counter=dict(type="counter", series=[dict(endpoint_url="engine", stats=dict(total=0))]))
    (root / "server_metrics_export.json").write_text(json.dumps(dict(
        summary=dict(phase_time_ranges=phases), metrics=metrics, warmup_metrics=metrics)))
    xid = "12345678-1234-4321-8901-123456789abc"
    wire = xid + "-01a2c7aa-f47d-76e5-ae7e-7938b995eadc"
    exports = [
        dict(metadata=dict(x_request_id=xid, benchmark_phase="profiling", phase_index=1, session_num=0,
                           request_start_ns=10*ns, request_end_ns=15*ns),
             metrics={k: dict(value=v) for k, v in dict(input_sequence_length=10, output_sequence_length=3,
                     time_to_first_token=4000, usage_prompt_cache_read_tokens=5, inter_token_latency=500).items()}),
        dict(metadata=dict(x_request_id="reuse", phase_index=1, session_num=1, was_cancelled=True)),
        dict(metadata=dict(x_request_id="lost", phase_index=1, session_num=2), error="failed"),
    ]
    (root / "profile_export.jsonl").write_text("".join(json.dumps(r) + "\n" for r in exports))
    with closing(sqlite3.connect(point / "credits")) as db:
        batch_log._load_request_times_module()._credit_schema(db)
        for j, key in enumerate([xid, "reuse", "lost", "abort"]):
            db.execute("insert into attempts(phase_index,credit,request,cancelled) values(1,?,?,?)", (j, key, j in (1, 3)))
            if j < len(exports):
                db.execute("insert into exports(phase_index,credit,request,included) values(1,?,?,?)", (j, key, j == 0))
        db.commit()
    streams = {}
    lines = []
    # Two overlapping chunks, a verified row in a mixed round, a retired decode, then a peer-only prompt.
    for dp in range(8):
        control, forward, pid = [], [], 100 + dp
        streams[target / f"control-{dp}-{pid}.jsonl"] = control
        streams[target / f"forward-{dp}-{pid}.jsonl"] = forward
        now = 10*ns

        def emit(name, i, **kw):
            stamp = now + (10 if name in ("verify", "finish", "commit", "send", "apply") and i else 0)
            control.append(dict(event=name, index=i, phase="serve", dp=dp, wall_ns=stamp, mono_ns=stamp, **kw))

        def admit(key, rid, prompt=10, pending=False):
            emit("admit", 0, id=key, rid=rid, prompt=prompt, limit=3, pending_abort=pending)

        def finish(i, key, rid, out, verifies, cache, terminal=True, verify=True):
            emit("finish", i, id=key, rid=rid, committed=out, streamed=out, verifies=verifies, cached=cache,
                 from_verify=verify, terminal=terminal, reason="length" if terminal else "abort",
                 abort_code=None if terminal else 1)

        emit("open", 0, verify_width=6)
        if dp == 0:
            admit(1, wire)
        if dp == 1:
            admit(1, "abort", 2)
        if dp == 2:
            admit(1, "peer", 1)
        if dp == 3:
            for k in (1, 2):
                emit("abort", 0, id=None, rid="reuse", notify=False)
                admit(k, "reuse", pending=True)
                finish(0, k, "reuse", 0, 0, 0, False, False)
        for i in range(1, 6):
            now = (10 + i)*ns + dp
            widths = [[3, 0, 0], [4, 0, 0], [6, 2, 0], [6, 0, 0], [0, 0, 1]][i-1] + [0]*5
            sizes = [int(x > 0) for x in widths]
            chunks = [int(0 < x < 6) for x in widths]
            emit("agreement", i, begin_ns=now-2, returned_ns=now-1, tokens=widths, sizes=sizes, extends=chunks)
            real, prompt = sizes[dp], chunks[dp]
            if real:
                lines.append(batch(10 + i, "Prefill" if prompt else "Decode", dp, running_req=1,
                                   new_seq=prompt, new_token=widths[dp]))
            full = [10, 2, 1][dp] if real else 0
            prefix = 3 if i == 1 else 6 if i == 2 else 0
            computed, cached = ((6 if i == 3 else 10), 5) if dp == 0 and i >= 3 else (0, 0)
            emit("dispatch", i, rows=[[1, full + int(i == 4), computed, cached]]*real, input=[widths[dp]]*real,
                 unresolved=[], prefix=[prefix]*prompt, prompt=[full]*prompt,
                 replay=[2 if i == 1 else 0]*prompt, idle=not real)
            f = dict(index=i, phase="serve", rows=real, first_id=1 if real else None, wall_ns=now+1, mono_ns=now+1,
                     submitted_ns=now+3, sync_begin_ns=now+4 if real else None, sync_end_ns=now+5 if real else None,
                     decode=["default", 4] if i == 4 else None, decode_ns=now+2 if i == 4 else None,
                     prefill=[8, 4] if prompt else None, prefill_ns=now+2 if prompt else None)
            forward.append(dict(event="forward", forward=f, dispatched=i))
            if dp == 0 and i >= 2:
                j = i - 1
                emit("verify", j, lengths=[1 if j < 3 else 4], flags=None, begin_ns=now, returned_ns=now+5)
                if j == 3:
                    finish(j, 1, wire, 3, 1, 5)
                emit("commit", j, rows=[[[0, 0, 5], [1, 0, 5], None, None][j-1]])
                if j == 2:
                    emit("send", i, rows=[[1, None, 1, 1, None]])
                if j == 3:
                    emit("send", i, rows=[[None, wire, 2, 3, "length"]])
                    emit("apply", i, begin_ns=now, layers=[2, 3], map=[[0], [1]])
            if real and dp:
                if dp == 1:
                    emit("abort", i, id=1, rid="abort", notify=False)
                emit("verify", i, lengths=[1], flags=[0], begin_ns=now, returned_ns=now+5)
                finish(i, 1, "abort" if dp == 1 else "peer", int(dp == 2), 0, 0, dp == 2)
                emit("commit", i, rows=[None])
                if dp == 2:
                    emit("send", i, rows=[[None, "peer", 1, 1, "length"]])
        if dp == 1:
            forward[2], forward[3] = forward[3], forward[2]
            forward[3]["dispatched"] = 4
        now = 16*ns
        emit("close", 5)
        forward.append(dict(event="close", dispatched=5, forward=None))
        for stream in (control, forward):
            for seq, row in enumerate(stream, 1):
                row.update(v=1, rank=dp, pid=pid, dropped=0, seq=seq)
                row.setdefault("mono_ns", 16*ns + seq)
                row.setdefault("wall_ns", 16*ns + seq)
    (point / "server.stderr.log").write_text("".join(lines))
    return streams


def _ts_run(point, streams, credits=True):
    for path, rows in streams.items():
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return batch_log.request_work_main([str(point), "--engine", "tokenspeed", "--ranks", "8", "--replay-window", "2",
                                        "--verify-rows", "6", "--forced", "3.51",
                                        "--events-dir", str(point / "events"), "--requests-out", str(point / "requests"),
                                        "--batches-out", str(point / "batches"), "--grace-s", "0.25",
                                        *(["--credit-db", str(point / "credits")] if credits else [])])


def test_ts_observer_membership_and_exposure(tmp_path, capsys):
    streams = _ts_fixture(tmp_path)
    assert _ts_run(tmp_path, streams) == 0
    got = json.loads(capsys.readouterr().out)
    rows = [json.loads(l) for l in (tmp_path / "requests").read_text().splitlines()]
    a, abort, peer, before, after = rows
    assert a["bridge"] == "gateway_uuid" and a["attempt"]["credit"] == 0 and a["client"]["phase_index"] == 1
    assert a["group"] == "drain" and a["totals"]["delivered"] == a["committed"] == 3
    assert a["totals"]["clipped"] == 2 and a["totals"]["discarded"] == 1
    assert a["totals"]["unused_samples"] == 5 and a["totals"]["context_sum"] == 41
    assert a["totals"]["chunks"] == 2 and a["totals"]["prompt"] == 7 and a["totals"]["replay"] == 2
    assert a["model"]["prompt_delta"] == a["model"]["replay_delta"] == a["model"]["short_interior"] == 0
    assert a["model"]["first"]["start"] == a["model"]["terminal"]["start"] == a["first_verify"] == 3
    assert a["model"]["first"]["error_ns"] == 0 and a["model"]["trailing"]
    assert a["model"]["verified_ns"] == a["model"]["mixed_ns"] == 10**9
    exposure = a["exposure"]["verified/M"]
    assert exposure["sending_ns"] == 500_000_000 and exposure["grace_ns"] == exposure["cancel_wait_ns"] == 250_000_000
    assert a["exposure"]["discarded/D"]["untimed"] == 1
    assert got["tail"]["thresholds"]["observed"] == [500]*3 and got["tail"]["counts"]["all_three"] == 1
    assert abort["attempt"]["credit"] == 3 and abort["attempt"]["cancelled"] == 1
    assert abort["group"] == "unexported" and abort["totals"]["aborts"] == 1
    assert peer["group"] == "unmatched" and peer["totals"]["delivered"] == 1
    assert before["id"] != after["id"] and before["bridge"] == after["bridge"] == "ambiguous"
    assert got["unmatched_exports"] == {"cancelled": 1, "profiling_error": 1}
    assert got["counts"]["abort_without_id"] == got["counts"]["pending_abort"] == 2
    assert got["ranks"]["0"]["decode_padding_rows"] == 3 and got["ranks"]["7"]["idle"] == 5
    assert got["updates"]["sending/apply"]["layers"] == 2
    batches = [json.loads(l) for l in (tmp_path / "batches").read_text().splitlines()]
    assert next(b["forward"]["prefill"] for b in batches if "forward" in b) == [8, 4]
    assert exposure["apply_overlap_ns"] == 10 and exposure["no_graph"] == 1
    assert [b["forward"]["index"] for b in batches if b.get("dispatch", {}).get("dp") == 1] == [1, 2, 3, 4, 5]


def test_ts_observer_wrong_opening_and_missing_send(tmp_path, capsys):
    streams = _ts_fixture(tmp_path)
    export = tmp_path / "aiperf/profile_export.jsonl"
    export.write_text(export.read_text().replace('"value": 4000', '"value": 3000'))
    # Separate the wrong opening from the verified row by a different lagged duration.
    log = tmp_path / "server.stderr.log"
    log.write_text(log.read_text().replace(ts(13), ts(13.01)))
    control = streams[tmp_path / "events/control-2-102.jsonl"]
    control.pop(-2)
    control[-1]["seq"] -= 1
    assert _ts_run(tmp_path, streams, credits=False) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["counts"]["incomplete"] == 1 and summary["model"]["scored_first_miss"] == 1
    a = json.loads((tmp_path / "requests").read_text().splitlines()[0])
    assert a["model"]["first"]["start"] == 2 and a["model"]["terminal"]["matches"]
    assert a["model"]["first"]["mixed_error_ns"] == -10_000_000
    assert a["model"]["first"]["error_ns"] == -10_000_000
    assert summary["model"]["scored_first_absolute_ns"] == 10_000_000


def test_ts_observer_warmup_and_untimed_profile(tmp_path, capsys):
    streams = _ts_fixture(tmp_path)
    root = tmp_path / "aiperf"
    metrics = root / "server_metrics_export.json"
    data = json.loads(metrics.read_text())
    phases = data["summary"]["phase_time_ranges"]
    phases["warmup"]["end_ns"] = 14_100_000_000
    phases["profiling"]["start_ns"] = 14_200_000_000
    metrics.write_text(json.dumps(data))
    log = root / "aiperf.log"
    log.write_text(log.read_text().replace("start_ns=10000000000", "start_ns=14200000000"))
    export = root / "profile_export.jsonl"
    export.write_text(export.read_text().replace('"profiling"', '"warmup"').replace('"phase_index": 1', '"phase_index": 0'))
    assert _ts_run(tmp_path, streams, credits=False) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["groups"]["warmup"]["verified"] == 1
    assert summary["dispatch"]["serve/warmup/M"]["rounds"] == 1
    assert summary["dispatch"]["serve/cancel_wait/P"]["untimed"] == 1
    assert summary["tail"]["eligible"] == summary["tail"]["excluded"] == 0


def test_ts_observer_batched_release_and_reused_wire(tmp_path, capsys):
    streams = _ts_fixture(tmp_path)
    rows = streams[tmp_path / "events/control-0-100.jsonl"]
    live, released = [e for e in rows if e["event"] == "send"]
    wire = released["rows"][0][1]
    rows.remove(live)
    released["rows"].insert(0, [None, wire, 1, 1, None])
    # A new admission reuses the exact same wire while the old trailing row is in flight.
    second = dict(next(e for e in rows if e["event"] == "admit"), id=2, index=4,
                  mono_ns=released["mono_ns"], wall_ns=released["wall_ns"])
    rows.insert(rows.index(released)+1, second)
    for seq, row in enumerate(rows, 1):
        row["seq"] = seq
    assert _ts_run(tmp_path, streams) == 0
    summary = json.loads(capsys.readouterr().out)
    a, b = [json.loads(line) for line in (tmp_path / "requests").read_text().splitlines()[:2]]
    assert a["bridge"] == b["bridge"] == "ambiguous"
    assert a["totals"]["delivered"] == 3 and a["totals"]["discarded"] == 1
    assert b["incomplete"] and "delivered" not in b["totals"]
    assert summary["unmatched_exports"]["drain"] == summary["tail"]["excluded"] == 1


def test_ts_observer_padding_and_unresolved_rows(tmp_path, capsys):
    streams = _ts_fixture(tmp_path)
    control = streams[tmp_path / "events/control-0-100.jsonl"]
    next(e for e in control if e["event"] == "verify" and e["index"] == 4)["flags"] = [2]
    peer = streams[tmp_path / "events/control-2-102.jsonl"]
    next(e for e in peer if e["event"] == "dispatch" and e["index"] == 5).update(
        rows=[None], unresolved=[[0, "unresolved"]])
    peer[:] = [e for e in peer if e["event"] not in ("finish", "send")]
    for seq, e in enumerate(peer, 1):
        e["seq"] = seq
    assert _ts_run(tmp_path, streams) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["counts"]["unfinished"] == summary["counts"]["unresolved_samples"] == 1
    assert summary["ranks"]["2"]["unresolved"] == summary["counts"]["unresolved_inputs"] == 1
    a = json.loads((tmp_path / "requests").read_text().splitlines()[0])
    assert a["totals"]["padding"] == a["totals"]["verified"] == 1
    assert a["totals"]["retained"] == 2 and a["totals"]["returned_verified"] == 4


def test_ts_observer_refuses_cross_launch_and_partial_records(tmp_path, capsys):
    import pytest
    streams = _ts_fixture(tmp_path)
    export = tmp_path / "aiperf/profile_export.jsonl"
    original = export.read_text()
    export.write_text(original.replace('"session_num": 0', '"session_num": 8'))
    with pytest.raises(SystemExit):
        _ts_run(tmp_path, streams)
    assert "wrong credit database" in capsys.readouterr().err
    export.write_text(original)
    last = tmp_path / "events/forward-7-107.jsonl"
    last.write_bytes(last.read_bytes().rstrip())
    with pytest.raises(SystemExit):
        _ts_run(tmp_path, {})
    assert "partial line" in capsys.readouterr().err
    log = tmp_path / "server.stderr.log"
    log.write_text(log.read_text().replace("#new-token: 3", "#new-token: 4"))
    with pytest.raises(SystemExit):
        _ts_run(tmp_path, streams)
    assert "indexed batch differ" in capsys.readouterr().err
    assert not (tmp_path / "batches").exists()


def test_ts_observer_rejects_loss_and_wrong_keys(tmp_path, capsys):
    import pytest
    clean = _ts_fixture(tmp_path)
    for role, event, change in [
        ("control", "open", dict(dropped=1)), ("forward", "close", dict(dispatched=6)),
        ("control", "agreement", dict(tokens=[3, 1] + [0]*6)), ("control", "dispatch", dict(index=2)),
        ("control", "dispatch", dict(input=[1])), ("forward", "forward", dict(pid=9)),
        ("control", "dispatch", dict(rows=[[1, 10, 0, 5]])),
        ("control", "verify", dict(lengths=[])), ("control", "commit", dict(index=2)),
        ("control", "admit", dict(seq=9)), ("control", "finish", dict(rid="unrelated")),
        ("forward", "forward", dict(forward=dict(clean[tmp_path / "events/forward-0-100.jsonl"][0]["forward"],
                                                 first_id=2))),
    ]:
        streams = copy.deepcopy(clean)
        rows = streams[tmp_path / f"events/{role}-0-100.jsonl"]
        next(r for r in rows if r["event"] == event).update(change)
        with pytest.raises(SystemExit):
            _ts_run(tmp_path, streams)
        assert "error:" in capsys.readouterr().err and not (tmp_path / "requests").exists()
    streams = copy.deepcopy(clean)
    streams[tmp_path / "events/control-0-100.jsonl"].pop()
    with pytest.raises(SystemExit):
        _ts_run(tmp_path, streams)
    assert "missing close" in capsys.readouterr().err
    (tmp_path / "events/forward-7-107.jsonl").unlink()
    with pytest.raises(SystemExit):
        _ts_run(tmp_path, {})
    assert "file per rank" in capsys.readouterr().err


def test_membership_rejects_observer_mode(tmp_path, capsys):
    import pytest
    with pytest.raises(SystemExit):
        batch_log.request_work_main([str(tmp_path), "--ranks", "8", "--engine", "vllm", "--forced", "3.51",
                                     "--verify-rows", "6", "--membership", "--events-dir", str(tmp_path),
                                     "--requests-out", "requests"])
    assert "--membership cannot be combined" in capsys.readouterr().err


def test_membership_opening_lag_and_holdout():
    import numpy as np
    t = np.array([0., 1., 2., 5., 8.])
    chunks = np.array([[1], [1], [0], [0], [0]])
    first, rank = np.array([2.01]), np.array([0])
    start = batch_log._nearest_opening(t, chunks, first, rank, 1)
    assert start.tolist() == [1]
    assert batch_log._nearest_opening(t, chunks, first, rank, 0).tolist() == [2]
    args = (t, np.array([1000., 3000., 3000., 0., 0.]), chunks[:, 0] > 0, first, start,
            np.array([1]), np.array([3]))
    for observed in (1., 1000.):
        scores = batch_log._membership_scores(*args, np.array([observed]), 501, 0., np.ones((5, 1)), rank)
        assert scores["span"] == 5.01 and scores["throughput"] == 100.
        assert scores["mixed_ms"] == 3000 and scores["interactivity"] == 1
        assert scores["p99_error"] == 1000 - observed


def test_membership_prices_select_predicted_tail():
    import numpy as np

    y = np.arange(1, 12)
    start = y - 1
    scores = batch_log._membership_scores(start, y ** 2, y % 2 == 0, start, start, np.ones_like(y), y,
                                          y[::-1], 200, 0., np.ones((11, 1)), np.zeros_like(y))
    assert scores["band"] == [1, 1, 0]
    prices = scores["pricing"]
    assert prices["pooled"]["prompt"] == dict(steps_per_token=5 / 66, ms_per_token=220 / 66)
    assert prices["tail"]["prompt"] == dict(steps_per_token=1 / 10, ms_per_token=10.)
    assert prices["tail"]["decode"]["steps_per_token"] == prices["tail"]["offset_ms"] == 0.


def test_membership_cuts_respect_rank_and_minimum():
    import numpy as np
    start, rank = np.array([0, 1, 1]), np.array([0, 0, 1])
    count, minimum = np.array([3, 2, 2]), np.array([2, 2, 2])
    g = np.array([[1, 0], [2, 1], [1, 1]])
    n = batch_log._trim_intervals(start, count, rank, g, minimum)
    assert n.tolist() == [2, 2, 2]
    assert np.array_equal(batch_log._occupancy(start, n, rank, g), g)
    try:
        batch_log._trim_intervals(start, count, rank, g, count)
    except ValueError:
        return
    raise AssertionError("mandatory overflow silently removed")


def test_membership_observed_compares_work_and_handoffs(tmp_path):
    import numpy as np
    import pytest

    client = dict(x_request_id="x", start=1., end=2., osl=4)
    req = dict(key=4, dp=0, client=client, last_index=12, reason="LENGTH", prompt=6,
               chunks=[[10, 2, 4, 1, 1, 1, 72]], spans=[[11, 13]], draws=[4, 3], kept=[3, 3], handed=[3, None],
               totals=dict(prompt=4, local=2, computed=4, emitted=4, clipped=1, prompt_emitted=1),
               first_result_ns=72, last_result_ns=75)
    path = tmp_path / "records"
    g, c = np.array([[0], [1], [1]]), np.array([[1], [0], [0]])
    args = path, [client], 10, np.array([0]), np.arange(3), g, 4*c, c, []
    warm = dict(key=3, dp=0, group="warmup_error", chunks=[[9, 0, 2]], last_index=9)
    path.write_text(json.dumps(warm) + "\n" + json.dumps(req))
    info, opens, count, rows, _, _ = batch_log._observed_vllm(*args)
    assert [opens[0], count[0], rows[0]] == [1, 1, 2]
    assert info["groups"]["success"]["trailing_raw"] == 3
    assert info["ranks"][0]["accepted"] == 3
    abort = dict(req, key=6, client=None, external="chatcmpl-" + "b"*36, reason="FINISHED_ABORTED",
                 last_decode_ns=None, totals=dict(req["totals"], decode_rows_untimed=1))
    path.write_text(json.dumps(abort))
    pending = path, [], 10, [], np.arange(2), g[:2], 4*c[:2], c[:2], ["b"*36]
    info = batch_log._observed_vllm(*pending)[0]
    assert info["ranks"][0]["pending"] == 1 and info["ranks"][0]["unscored_rows"] == 2
    path.write_text(json.dumps(dict(abort, handed=[3, 3])))
    with pytest.raises(ValueError, match="pending tail"):
        batch_log._observed_vllm(*pending)
    path.write_text(json.dumps(req))
    g[-1, 0] = 0
    with pytest.raises(ValueError, match="decode"):
        batch_log._observed_vllm(*args)
    g[-1, 0] = 1
    path.write_text(json.dumps(req) + "\n" + json.dumps(dict(req, key=9)))
    with pytest.raises(ValueError, match="ambiguous observer"):
        batch_log._observed_vllm(*args)
    path.write_text(json.dumps(dict(req, spans=[[12, 14]])))
    with pytest.raises(ValueError, match="noncontiguous"):
        batch_log._observed_vllm(*args)


def test_membership_conditions_on_openings_only_when_requested(tmp_path):
    import numpy as np
    import pytest

    success = [dict(x_request_id=str(i), cid="c", start=0., end=4., isl=5, osl=5, ttft_s=2.,
                    gaps=2, gap_sum=20., itl_ms=5.) for i in range(11)]
    c = np.array([[11], [1], [0], [0], [0]])
    g = np.array([[0], [11], [12], [0], [0]])
    data = (success, np.arange(5), np.full(5, 10.), g, 5*c, c, [], {"c": {0: 12}}, [], np.array([[0., 0., 4.]]))
    counters = {"vllm:request_success": [(dict(engine="0", finished_reason="length"), 12)]}
    for field, n in (("generation_tokens", 59), ("spec_decode_num_drafts", 23),
                     ("spec_decode_num_accepted_tokens", 46), ("prompt_tokens", 60)):
        counters["vllm:" + field] = [(dict(engine="0"), n)]
    args = data, counters, 3.51, 3., 0, 6
    with pytest.raises(ValueError, match="insufficient prompt"):
        batch_log._membership(*args)
    path = tmp_path / "observed"
    with path.open("w") as f:
        for j, client in enumerate(success + [None]):
            i = int(client is None)
            req = dict(dp=0, key=j, client=client, external="chatcmpl-" + "a"*36, reason="LENGTH", prompt=5,
                       chunks=[[i, 0, 5, 1, 1, 1, 20]], spans=[[i+1, 3]], last_index=2, draws=[3, 3][i:],
                       kept=[3, 1][:2-i], handed=[3, 1][:2-i], first_result_ns=20, last_result_ns=80,
                       totals=dict(prompt=5, computed=5, local=0, emitted=5-i, clipped=2-2*i, prompt_emitted=1))
            print(json.dumps(req), file=f)
    out = batch_log._membership(*args, observed=path, dropped=["a"*36])
    assert out["observed"]["prompt_overflow"].tolist() == [10]
    assert out["observed"]["opening_errors"].tolist() == [11]
    for label in ("short", "long"):
        assert out["tests"][label]["allocation"]["wrong"] == 0


def test_membership_equal_totals_can_assign_wrong_ids():
    import numpy as np

    a = np.array
    got = batch_log._allocation_check(a([0, 0]), a([1, 2]), a([0, 0]), a([2, 1]), a([0, 0]),
                                      a([4, 4]), a([10., 20.]), a([4., 4.]), [0, 1],
                                      [dict(x_request_id=x) for x in "ab"], 10)
    assert got["wrong"] == got["band_wrong"] == 2
    assert got["missing"] == got["extra"] == 1
    assert got["examples"][0] == ["a", 0, 10, 10, 1, 2, 2.5, 4.]


def test_membership_rank_ambiguity_and_output():
    import numpy as np
    rows = [dict(x_request_id=k, prompt=10, cached=0, tokens=4) for k in ("a", "b")]
    start, end = np.array([1, 1]), np.array([3, 3])
    g = np.array([[0, 0], [1, 1], [1, 1]])
    chunks = np.array([[1, 1], [0, 0], [0, 0]])
    domains, _ = batch_log._terminal_domains(rows, start, end, g, chunks, np.zeros_like(g), 6)
    args = (rows, start, end, domains, g, 10*chunks, np.zeros_like(g), 0)
    _, info, _ = batch_log._rank_solution(*args, np.array([4, 4]))
    assert sorted(info["ambiguous"]) == ["a", "b"]
    rows[0]["tokens"] = 5
    ranks, info, _ = batch_log._rank_solution(*args, np.array([4, 5]))
    assert info["ambiguous"] == [] and ranks.tolist() == [1, 0]


def test_membership_router_keeps_failed_and_missing_turns(tmp_path):
    log = tmp_path / "server.stdout.log"
    log.write_text("".join(f"2026-12-26 04:00:0{i} Consistent hash routing: key='header:x-correlation-id:s' "
                           "-> worker='http://localhost:21001@0' (index=5)\n" for i in range(4)))
    records = [dict(x_request_id=str(i), cid="s", phase="profiling" if i else "warmup",
                    error=i == 1, cancelled=False, start=i, end=i+.5) for i in range(3)]
    event = dict(dp=0, i=0, start=1., gpu_ms=3., gen_reqs=1, ctx_reqs=0, ctx_tokens=0, gen_tokens=6)
    data = batch_log._membership_load(tmp_path, 0, 5, records, 1, 6, steps=[event])
    assert data[7]["s"] == {0: 4}
    assert data[-1][:, 2].tolist() == [1.5, 5.]
    assert data[-1][1, 0] - data[-1][0, 0] == 2.


def test_request_work_counts_unexported_length_and_abort() -> None:
    ids = ["a"*36, "b"*36, "c"*36]
    lines = []
    for i, rid in enumerate(ids):
        lines.append(log_fixtures.request_accepted(T+1, rid, 20, max_new=6))
        line = request_finished(T+2+i, rid, 20, 10, out=1 if i == 2 else 6)
        lines.append(line.replace("length", "abort") if i == 2 else line)
    records = [dict(x_request_id=ids[0], phase="profiling", error=False, cancelled=False,
                    end=T+2, isl=20, cache_read=10, osl=6)]
    averages = dict(zip(ids, [2.5, 2.5, 0]))
    args = (batch_log.request_lines(lines), averages, T, T+2.5, T+5)
    out = batch_log.request_work(records, *args, replay_window=8, forced=3.5, drain_rounds=1)
    g = out["groups"]
    assert g["sending/length"]["expected_verifies"] == 2
    assert g["unexported/length"]["verifies"] == 2 and g["unexported/length"]["retained_drafts"] == 3
    assert g["unexported/length"]["min_verifies_dispatched_before_stop"] == 1
    assert g["unexported/abort"]["verifies"] == 0 and g["unexported/abort"]["replay"] == 8
    assert out["totals"]["unscored"]["prompt_work"] == 36 and out["totals"]["scored"]["max_cut"] == 3
    assert out["totals"]["unscored"]["unfilled"] == 5
    for bad in (records * 2, [dict(records[0], x_request_id="other")]):
        try:
            batch_log.request_work(bad, *args)
        except ValueError:
            continue
        raise AssertionError("ambiguous or missing ID accepted")


def test_pressure_cli() -> None:
    lines = [batch(T + 1, "Mix", 0, new_seq=1, new_token=8192, running_req=4, queue_req=1),
             batch(T + 1.1, "Mix", 0, new_seq=1, new_token=8192, running_req=4), _decode_pages(T + 2, 0, 3, 40, 10),
             batch(T + 3, "Prefill", 1, new_seq=2, new_token=900)]
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "server.log"
        log.write_text("".join(lines))
        w = f"w={ts(T)},{ts(T + 10)}"
        p = subprocess.run([sys.executable, str(HERE / "batch_log.py"), "pressure", str(log), "--window", w],
                           capture_output=True, text=True, check=True)
        assert "| w | 0 | 0/2/1 | 3/3 | 4 | 0/1 (0.333) | 3/3 | 40 (0.4000) | 50 (0.5000) | 100 | 8192 |" in p.stdout, p.stdout
        assert "w all: retract=0" in p.stdout
        p = subprocess.run([sys.executable, str(HERE / "batch_log.py"), "pressure", str(log), "--window", w, "--json"],
                           capture_output=True, text=True, check=True)
        res = json.loads(p.stdout)["w"]
        assert res["ranks"]["0"]["full_budget"]["mix"]["n"] == 1 and res["ranks"]["1"]["lines"]["Prefill"] == 1


def test_pressure_window_takes_the_epoch_seconds_prefix_share_json_prints() -> None:
    """prefix-share --json gives "window": {"start", "end" (epoch seconds), "start_utc", "end_utc"}; each form is the
    same window for pressure."""
    lines = [batch(T + 1, "Mix", 0, new_seq=1, new_token=8192, running_req=4, queue_req=1),
             batch(T + 3, "Prefill", 1, new_seq=2, new_token=900), batch(T + 30, "Prefill", 1, new_seq=1, new_token=7)]
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "server.log"
        log.write_text("".join(lines))
        out = {}
        for form, bounds in (("iso", f"{ts(T)},{ts(T + 10)}"), ("epoch", f"{T},{T + 10}"),
                             ("printed", f"{T:.6f},{T + 10:.6f}"),
                             ("utc", f"{batch_log._utc(T)},{batch_log._utc(T + 10)}")):
            p = subprocess.run([sys.executable, str(HERE / "batch_log.py"), "pressure", str(log), "--window",
                                f"w={bounds}", "--json"], capture_output=True, text=True, check=True)
            out[form] = json.loads(p.stdout)
        assert out["epoch"]["w"]["ranks"]["1"]["lines"]["Prefill"] == 1, "the line at T+30 is outside the window"
        assert out["iso"] == out["epoch"] == out["printed"] == out["utc"]
        p = subprocess.run([sys.executable, str(HERE / "batch_log.py"), "pressure", str(log), "--window",
                            f"w={T}", "--json"], capture_output=True, text=True, check=True)  # open end: to the log's end
        assert json.loads(p.stdout)["w"]["ranks"]["1"]["lines"]["Prefill"] == 2


def test_pressure_notes_a_prefill_bound_rank_whose_running_comes_from_ramp_decode_lines() -> None:
    """r9-c384: in a prefill-bound window "running" (Decode lines) came from the ramp and drain. A rank whose Decode
    lines x --decode-log-interval are fewer than its Prefill/Mix lines gets a stderr note with the Prefill/Mix lines'
    #running-req; a decode-bound rank gets none, and stdout and --json are what they were."""
    lines = [_decode_pages(T + 0.1, 0, 5, 10, 30), _decode_pages(T + 0.2, 0, 7, 10, 30)]  # rank 0: ramp, then Mix
    lines += [batch(T + 1 + 0.3 * i, "Mix", 0, new_seq=1, new_token=8192, running_req=50 + i) for i in range(10)]
    lines += [batch(T + 1, "Mix", 1, new_seq=1, new_token=8192, running_req=9),  # rank 1: mostly decode-only rounds
              batch(T + 1.3, "Mix", 1, new_seq=1, new_token=8192, running_req=9)]
    lines += [_decode_pages(T + 2 + 0.1 * i, 1, 8, 10, 30) for i in range(10)]
    w = f"w={ts(T)},{ts(T + 10)}"
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "server.log"
        log.write_text("".join(lines))
        cmd = [sys.executable, str(HERE / "batch_log.py"), "pressure", str(log), "--window", w, "--decode-log-interval", "1"]
        p = subprocess.run(cmd, capture_output=True, text=True, check=True)
        assert p.stderr.splitlines() == [
            "batch_log.py pressure: note: window w rank 0 is prefill-bound (2 Decode lines x interval 1 < 10 Prefill/Mix "
            "lines): its running med/max 6/7 is read from Decode lines (ramp and drain); the Prefill/Mix lines' "
            "#running-req med/max is 54.5/59 (10 lines)"], p.stderr
        assert "| w | 0 | 0/10/2 | 6/7 |" in p.stdout and "| w | 1 | 0/2/10 | 8/8 |" in p.stdout, p.stdout
        res = batch_log.pressure(batch_log.parse_lines(lines), [batch_log.parse_window(w)])
        assert batch_log.render_pressure(res) + "\n" == p.stdout
        j = subprocess.run(cmd + ["--json"], capture_output=True, text=True, check=True)
        assert j.stderr == p.stderr and json.loads(j.stdout)["w"]["ranks"]["0"]["running"] == {"median": 6.0, "max": 7}
        # at --decode-log-interval 40 two Decode lines stand for 80 decode rounds: not prefill-bound
        p = subprocess.run(cmd[:-2] + ["--decode-log-interval", "40"], capture_output=True, text=True, check=True)
        assert p.stderr == ""


def test_pressure_engine_vllm_summarizes_the_stats_lines_per_window() -> None:
    """pressure --engine vllm: vLLM's periodic stats lines (fixtures/engine-logs, the Rust frontend's sum over engines,
    local time -05:00) per window; the year comes from the first window; other modes keep refusing --engine vllm."""
    log = HERE / "fixtures" / "engine-logs" / "vllm-dp2-stats-lines.log"
    argv = [sys.executable, str(HERE / "batch_log.py"), "pressure", str(log), "--engine", "vllm", "--log-utc-offset=-05:00",
            "--window", "a=2026-12-03T05:54:00Z,2026-12-03T05:54:20Z", "--window", "b=2026-12-03T05:54:20Z,2026-12-03T05:54:40Z"]
    res = json.loads(subprocess.run(argv + ["--json"], capture_output=True, text=True, check=True).stdout)
    a, b = res["a"]["all"], res["b"]["all"]
    assert (a["stats_lines"], a["running"], a["waiting"], a["kv_used_pct"]) == (
        1, {"median": 65, "max": 65}, {"median": 3, "max": 3}, {"median": 9.4, "max": 9.4})
    assert (b["stats_lines"], b["running"], b["waiting"]) == (2, {"median": 111.5, "max": 158}, {"median": 45.5, "max": 91})
    assert abs(b["kv_used_pct"]["median"] - 17.25) < 1e-9 and b["spec"]["lines"] == 2
    table = subprocess.run(argv, capture_output=True, text=True, check=True).stdout
    assert "| b | all | 2 | 112/158 | 46/91 | 17.2/24.5 |" in table, table
    sglang = HERE / "fixtures" / "engine-logs" / "sglang-dp2tp2-batch-lines.log"
    empty = subprocess.run(argv[:3] + [str(sglang)] + argv[4:], capture_output=True, text=True)
    assert empty.returncode != 0 and "no vLLM stats" in empty.stderr
    refused = subprocess.run([sys.executable, str(HERE / "batch_log.py"), "dp-spread", str(log), "--engine", "vllm",
                              "--window", "a=2026-12-03T05:54:00Z"], capture_output=True, text=True)
    assert refused.returncode != 0 and "invalid choice" in refused.stderr


def test_dp_transitions_pairs_ranks_and_counts_what_follows_an_all_prefill_round() -> None:
    # Rounds 0.5 s apart; the ranks' lines of a round 1 ms apart. Kinds: PP, PM, PP, P-, MM, PP, PP; a Decode line of
    # rank 1 does not make a round; the last line falls outside the window.
    plan = [("Prefill", "Prefill"), ("Prefill", "Mix"), ("Prefill", "Prefill"), ("Prefill", None),
            ("Mix", "Mix"), ("Prefill", "Prefill"), ("Prefill", "Prefill")]
    lines = []
    for i, kinds in enumerate(plan):
        for rank, kind in enumerate(kinds):
            if kind is not None:
                lines.append(batch(T + 0.5 * i + 0.001 * rank, kind, rank, new_seq=1, new_token=8192))
    lines += [batch(T + 1.75, "Decode", 1, running_req=2), batch(T + 20, "Prefill", 0, new_seq=1)]
    want = {"ranks": [0, 1], "rounds": 7, "kinds": {"PP": 4, "PM": 1, "P-": 1, "MM": 1},
            "after_all_prefill": {"PM": 1, "P-": 1, "PP": 1}}
    assert batch_log.dp_transitions(batch_log.parse_lines(lines), T - 1, T + 10) == want
    # --ranks 3: a rank without lines is "-" in every round
    three = batch_log.dp_transitions(batch_log.parse_lines(lines), T - 1, T + 10, ranks=(0, 1, 2))
    assert three["kinds"] == {"PP-": 4, "PM-": 1, "P--": 1, "MM-": 1} and three["after_all_prefill"] == {}
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "server.log"
        log.write_text("".join(lines))
        p = subprocess.run([sys.executable, str(HERE / "batch_log.py"), "dp-transitions", str(log),
                            "--window", f"w={ts(T - 1)},{ts(T + 10)}"], capture_output=True, text=True, check=True)
        assert json.loads(p.stdout) == {"window": "w", **want}


def test_the_run_record_names_the_logs_time_zone():
    """A TokenSpeed log's naive local times read in the server's zone from manage_server.py's run.json beside it
    (server_time_zone), whatever this process's TZ; --log-utc-offset or no zone in the record keep the old reading."""
    line = "[2026-12-03 01:23:13,176 ATTN TP RANK 0] Decode batch. #running-req: 4, #new-seq: 0, #new-token: 0\n"
    code = ("import sys, json; sys.path.insert(0, sys.argv[1]); import batch_log as b; "
            "ns = type('A', (), {'log_utc_offset': None, 'run_record': None})(); "
            "b.apply_record_time_zone(ns, sys.argv[2]); print(json.dumps(b.parse_ts(open(sys.argv[2]).read())[0]))")
    with tempfile.TemporaryDirectory() as name:
        d = Path(name)
        (d / "server.stderr.log").write_text(line)
        env = {"TZ": "UTC", "PATH": "/usr/bin:/bin"}
        read = lambda: json.loads(subprocess.run([sys.executable, "-c", code, str(HERE), str(d / "server.stderr.log")],
                                                 env=env, capture_output=True, text=True, check=True).stdout)
        naive = read()  # no record: this process's TZ (UTC)
        (d / "run.json").write_text(json.dumps({"server_time_zone": {"name": "America/New_York", "utc_offset": "-05:00"}}))
        new_york = read()
        (d / "run.json").write_text(json.dumps({"server_time_zone": {"name": None, "utc_offset": "-05:00"}}))
        offset_only = read()
    utc = datetime.datetime(2026, 12, 3, 1, 23, 13, 176000, tzinfo=datetime.timezone.utc).timestamp()
    assert abs(naive - utc) < 1e-3, naive
    assert abs(new_york - (utc + 5 * 3600)) < 1e-3, new_york
    assert abs(offset_only - (utc + 5 * 3600)) < 1e-3, offset_only


def test_trace_steps_matches_lines_to_trace_steps() -> None:
    """trace-steps: each rank-1 line in [step start - lead, next start - lead) belongs to that step (a Mix line 1 ms
    after its step's first kernel, a Decode line), a step without a line gets '-'; --grid-index matches an extend
    step to the Prefill/Mix line with #new-token equal to its grid within the tolerance."""
    t0 = 1_800_000_000.0
    log = "".join([batch(t0 + 0.0001, "Decode", 1, running_req=7, seq=82745.3),
                   batch(t0 + 0.0001, "Decode", 0, running_req=3),
                   batch(t0 + 0.0351, "Mix", 1, new_seq=1, new_token=2888, cached_token=56704, running_req=7),
                   batch(t0 + 0.3, "Prefill", 1, new_seq=1, new_token=1128, cached_token=72448, running_req=7)])
    steps = [dict(rank="r", step=str(i), start_utc=ts(t0 + s), wall_us=str(w), n_kernels=str(n))
             for i, (s, w, n) in enumerate([(0.0, 34000.0, 1921), (0.034, 160000.0, 5305), (0.194, 34000.0, 1921)])]
    with tempfile.TemporaryDirectory() as d:
        p = Path(d)
        (p / "server.stderr.log").write_text(log)
        with open(p / "steps.csv", "w") as fh:
            fh.write("rank,step,start_utc,wall_us,n_kernels\n" + "".join(
                f"{r['rank']},{r['step']},{r['start_utc']},{r['wall_us']},{r['n_kernels']}\n" for r in steps))
        (p / "index.csv").write_text("rank,step,file,wall_us,busy_us,n_kernels,start_utc,grid_match\n"
                                     "r,1,f,160000.0,1,5305,x,2888\nr,2,f,34000.0,1,1921,x,1128\n")
        out = subprocess.run([sys.executable, str(HERE / "batch_log.py"), "trace-steps", str(p / "steps.csv"),
                              str(p / "server.stderr.log"), "--dp-rank", "1", "--log-utc-offset", "+00:00",
                              "--grid-index", str(p / "index.csv")], check=True, capture_output=True, text=True).stdout
    import csv as _csv, io
    rows = list(_csv.DictReader(io.StringIO(out)))
    assert [r["kinds"] for r in rows] == ["Decode", "Mix", "-"]
    assert rows[0]["running"] == "7" and rows[0]["avg_seq_len"] == "82745.3"
    assert rows[1]["new_token"] == "2888" and rows[1]["cached_token"] == "56704" and float(rows[1]["lag_ms"]) > 0
    assert rows[1]["grid_cached_token"] == "56704" and rows[1]["line_offsets_ms"] == "Mix@1.1"
    # step 2 has no line in its window (the Prefill line is 106 ms later), but its grid finds it within 3 s
    assert rows[2]["grid_new_token"] == "1128" and rows[2]["grid_cached_token"] == "72448"


def test_memory_dump_states_groups_and_history() -> None:
    """batch_log.py memory-dump: block states (live, pending free after record_stream, cached free), per-stream
    groups, the cached-free distribution, sites, and the most bytes pending free at once in the history."""
    G, M = 1 << 30, 1 << 20
    fr = lambda name: [{"name": name, "filename": "/x/model.py", "line": 7},
                       {"name": "wrap", "filename": "/usr/lib/torch/nn/module.py", "line": 1}]
    snap = {"segments": [
        {"stream": 0, "segment_pool_id": (0, 0), "segment_type": "large", "total_size": 4 * G,
         "blocks": [{"size": 4 * G, "state": "active_allocated", "frames": fr("kv")}]},
        {"stream": 9, "segment_pool_id": (0, 0), "segment_type": "large", "total_size": 2 * G,
         "blocks": [{"size": 1280 * M, "state": "active_pending_free", "frames": fr("hc_post")},
                    {"size": 768 * M, "state": "inactive"}]},
        {"stream": 9, "segment_pool_id": (0, 0), "segment_type": "large", "total_size": 2 * G,
         "blocks": [{"size": 1280 * M, "state": "active_pending_free", "frames": fr("hc_post")},
                    {"size": 1 * M, "state": "inactive"}, {"size": 767 * M, "state": "active_allocated", "frames": fr("out")}]}],
        "device_traces": [[{"action": "snapshot", "time_us": 0}], [
            {"action": "alloc", "addr": 1, "size": G, "time_us": 1_000_000},
            {"action": "segment_alloc", "addr": 1, "size": 2 * G, "time_us": 1_000_000, "frames": fr("out")},
            {"action": "free_requested", "addr": 1, "size": G, "time_us": 1_500_000},
            {"action": "alloc", "addr": 2, "size": G, "time_us": 2_000_000},
            {"action": "free_requested", "addr": 2, "size": G, "time_us": 2_100_000},
            {"action": "free_completed", "addr": 1, "size": G, "time_us": 3_000_000},
            {"action": "free_completed", "addr": 2, "size": G, "time_us": 3_000_000}]]}
    meta = {"trigger": {"time": 1.8e9, "free_bytes": G, "total_bytes": 288 * G, "threshold_bytes": 8 * G},
            "memory_stats": {"allocated_bytes.all.current": 5 * G, "num_alloc_retries": 3, "other": 1}}
    res = batch_log.memory_dump_summary(snap, meta, top=5, frames=2)
    assert res["states"]["active_pending_free"] == {"blocks": 2, "bytes": 2560 * M}
    assert res["states"]["inactive"]["bytes"] == 769 * M
    assert res["memory_stats"] == {"allocated_bytes.all.current": 5 * G, "num_alloc_retries": 3}
    g9 = [g for g in res["groups"] if g["stream"] == 9][0]
    assert (g9["segments"], g9["reserved"], g9["live"], g9["pending_free"], g9["cached_free"], g9["largest_cached_free"]) == (
        2, 4 * G, 767 * M, 2560 * M, 769 * M, 768 * M)
    assert res["free_blocks"]["largest"] == 768 * M and res["free_blocks"]["buckets"] == {
        "<2MiB": {"blocks": 1, "bytes": M}, "512MiB-1GiB": {"blocks": 1, "bytes": 768 * M}}
    assert res["pending_sites"] == [{"size": 1280 * M, "count": 2, "bytes": 2560 * M, "site": "hc_post@model.py:7"}]
    assert res["largest_live"][0]["site"] == "kv@model.py:7"
    tr = res["trace"]
    assert tr["max_pending_free"] == 2 * G and tr["max_pending_free_at_s"] == 1.1 and tr["live_change_then"] == 0
    assert tr["segment_alloc_sites"] == [{"site": "out@model.py:7", "segments": 1, "bytes": 2 * G}]
    text = batch_log.render_memory_dump("d", res)
    assert "active_pending_free=2.50" in text and "most pending free at once 2.00 GiB at +1.1 s" in text


def test_memory_dump_cli_reads_pickle_and_its_json() -> None:
    """batch_log.py memory-dump PICKLE: the pickle read without torch, the .json beside it joined when present."""
    import pickle
    G = 1 << 30
    snap = {"segments": [{"stream": 0, "segment_pool_id": (0, 0), "segment_type": "large", "total_size": 2 * G,
                          "blocks": [{"size": G, "state": "active_allocated"}, {"size": G, "state": "inactive"}]}],
            "device_traces": []}
    with tempfile.TemporaryDirectory() as d:
        a, b = Path(d) / "memwatch-r0-0.pickle", Path(d) / "memwatch-r1-0.pickle"
        for p in (a, b):
            p.write_bytes(pickle.dumps(snap))
        a.with_suffix(".json").write_text(json.dumps({"trigger": {"rank": 0, "dump_index": 0, "time": T,
                                                                  "free_bytes": G, "total_bytes": 288 * G}}))
        cmd = [sys.executable, str(HERE / "batch_log.py"), "memory-dump", str(a), str(b)]
        js = json.loads(subprocess.run(cmd + ["--json"], capture_output=True, text=True, check=True).stdout)
        text = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    assert js[str(a)]["trigger"]["rank"] == 0 and "trigger" not in js[str(b)] and js[str(b)]["trace"] is None
    assert js[str(b)]["free_blocks"] == {"blocks": 1, "bytes": G, "largest": G, "buckets": {">=1GiB": {"blocks": 1, "bytes": G}}}
    assert text.count("== ") == 2 and "trigger: utc 2027-01-15T08:00:00" in text and "free 1.00 GiB of 288.00" in text


def test_rounds_mode_gives_round_time_decode_rows_prompt_tokens_and_lockstep_peers() -> None:
    """Two ranks in lockstep: a Mix round (87 decode rows beside a 2,038-token chunk), then a decode-only round on rank
    0 while rank 1 prefills, then a Decode round of both, dispatched 150 and 40 ms apart. Each line's round and the
    round's time come from dp_rounds: at --lag 0 the gap after the round's own lines, at the default lag 1 (ROUND_LAG,
    TokenSpeed's overlap scheduler) the gap after the next round's lines, so the Mix round's time is the 40 ms gap."""
    lines = [batch(T, "Mix", 0, new_seq=1, new_token=2560, running_req=88, cached_token=109000),
             batch(T + 0.002, "Mix", 1, new_seq=2, new_token=2560, running_req=89),
             batch(T + 0.150, "Decode", 0, running_req=87, seq=128000.5),
             batch(T + 0.151, "Prefill", 1, new_seq=1, new_token=900, running_req=88),
             batch(T + 0.190, "Decode", 0, running_req=87, seq=128004.0),
             batch(T + 0.191, "Decode", 1, running_req=87, seq=127000.0)]
    runs = {}
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "server.stderr.log"
        log.write_text("".join(lines))
        for lag in (None, "0"):
            out = subprocess.run([sys.executable, str(HERE / "batch_log.py"), "rounds", str(log), "--window",
                                  f"{ts(T)},{ts(T + 1)}", "--verify-rows", "6"] + (["--lag", lag] if lag else []),
                                 capture_output=True, text=True, check=True)
            runs[lag] = json.loads(out.stdout)
    rows = runs["0"]
    assert [(r["rank"], r["kind"], r["round"]) for r in rows] == [(0, "Mix", 0), (1, "Mix", 0), (0, "Decode", 1),
                                                                  (1, "Prefill", 1), (0, "Decode", 2), (1, "Decode", 2)]
    m0, m1, d0, p1, e0, e1 = rows
    assert abs(m0["step_ms"] - 150.0) < 1e-3 and m0["decode_rows"] == 87 and m0["prompt_tokens"] == 2560 - 6 * 87
    assert m1["decode_rows"] == 87 and m1["prompt_tokens"] == 2038 and m0["cached_token"] == 109000
    assert m0["peer_kinds"] == {"Prefill": 0, "Mix": 1, "Decode": 0}
    assert d0["decode_rows"] == 87 and d0["prompt_tokens"] == 0 and d0["peer_kinds"]["Prefill"] == 1
    assert abs(d0["step_ms"] - 40.0) < 1e-3 and e0["step_ms"] is None and e0["avg_seq_len"] == 128004.0
    assert p1["prompt_tokens"] == 900 - 6 * 87
    lag1 = runs[None]
    assert [r["round"] for r in lag1] == [r["round"] for r in rows]
    assert abs(lag1[0]["step_ms"] - 40.0) < 1e-3 and abs(lag1[1]["step_ms"] - 40.0) < 1e-3
    assert lag1[2]["step_ms"] is None and lag1[4]["step_ms"] is None
    # the rows of a window take their time from rounds after it: the Mix round alone in the window, lag 1
    ev = batch_log.parse_lines(lines)
    only = batch_log.round_rows(ev, T, T + 0.1, 6)
    assert len(only) == 2 and abs(only[0]["step_ms"] - 40.0) < 1e-3
    assert batch_log.ROUND_LAG == 1 and [r["ms"] is None for r in batch_log.dp_rounds(ev, lag=0)] == [False, False, True]


def test_rounds_petit_sub_batch_counts_the_calls_every_rank_agrees_on() -> None:
    """--petit-sub-batch 2560: a Mix round where rank 0 enters 7,000 prompt tokens beside 100 decode rows (7,600 MoE
    rows) and rank 1 only decodes (100 rows x 6), so both ranks make ceil(7,600 / 2,560) = 3 calls; then a Decode
    round of 168 rows a rank (1,008 MoE rows), one call. --calls-summary groups them by calls."""
    lines = [batch(T, "Mix", 0, new_seq=1, new_token=7600, running_req=101),
             batch(T + 0.001, "Decode", 1, running_req=100),
             batch(T + 0.200, "Decode", 0, running_req=168),
             batch(T + 0.201, "Decode", 1, running_req=168)]
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "server.stderr.log"
        log.write_text("".join(lines))
        base = [sys.executable, str(HERE / "batch_log.py"), "rounds", str(log), "--window", f"{ts(T)},{ts(T + 1)}",
                "--verify-rows", "6", "--petit-sub-batch", "2560"]
        rows = json.loads(subprocess.run(base, capture_output=True, text=True, check=True).stdout)
        summary = json.loads(subprocess.run(base + ["--calls-summary"], capture_output=True, text=True,
                                            check=True).stdout)
        refused = subprocess.run(base[:-4] + ["--petit-sub-batch", "2560"], capture_output=True, text=True)
    assert [(r["rank"], r["kind"], r["moe_rows"], r["round_moe_rows"], r["petit_calls"]) for r in rows] == [
        (0, "Mix", 7600, 7600, 3), (1, "Decode", 600, 7600, 3), (0, "Decode", 1008, 1008, 1),
        (1, "Decode", 1008, 1008, 1)]
    assert rows[0]["prompt_tokens"] == 7000
    assert summary == [
        {"petit_calls": 1, "rounds": 1, "mix_lines": 0, "prefill_lines": 0, "lines_above_sub_batch_prompt": 0,
         "mix_lines_above_sub_batch_prompt": 0, "max_prompt_tokens": 0, "max_mix_prompt_tokens": 0,
         "max_new_token": 0},
        {"petit_calls": 3, "rounds": 1, "mix_lines": 1, "prefill_lines": 0, "lines_above_sub_batch_prompt": 1,
         "mix_lines_above_sub_batch_prompt": 1, "max_prompt_tokens": 7000, "max_mix_prompt_tokens": 7000,
         "max_new_token": 7600}]
    assert refused.returncode == 2 and "--verify-rows" in refused.stderr


def test_gate_stall_ms_sets_the_stall_class_threshold() -> None:
    """A full-budget Mix line followed by a 1.2 s round (a large prefill chunk) among 0.1 s decode rounds: under the
    default 1 s threshold that round is a stall and its time leaves its class; with --stall-ms 2000 it counts in its
    class again. A threshold that is not positive is refused."""
    lines, t = [], T
    for i in range(12):
        for rank in (0, 1):
            if i == 5:
                lines.append(batch(t + 0.001 * rank, "Mix", rank, new_seq=1, new_token=32512, running_req=11,
                                   queue_req=1))
            else:
                lines.append(batch(t + 0.001 * rank, "Decode", rank, running_req=10, queue_req=0))
        t += 1.2 if i == 5 else 0.1
    events = batch_log.parse_lines(lines)
    default = batch_log.gate_rounds(events, T, t, parts=1)
    wide = batch_log.gate_rounds(events, T, t, parts=1, stall_ms=2000.0)
    assert default["stall_ms"] == 1000.0 and wide["stall_ms"] == 2000.0
    d, w = default["all"]["classes"], wide["all"]["classes"]
    assert d["stall"]["rounds"] == 1 and w["stall"]["rounds"] == 0 and w["stall"]["s"] == 0
    assert d["mixed"]["rounds"] == w["mixed"]["rounds"] == 1
    assert abs(d["stall"]["s"] - 1.2) < 1e-3 and abs(w["decode_only"]["s"] - d["decode_only"]["s"] - 1.2) < 1e-3
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "server.stderr.log"
        log.write_text("".join(lines))
        argv = [sys.executable, str(HERE / "batch_log.py"), "gate", str(log), "--window", f"{ts(T)},{ts(t)}",
                "--parts", "1", "--json"]
        cli = json.loads(subprocess.run(argv + ["--stall-ms", "2000"], capture_output=True, text=True,
                                        check=True).stdout)
        refused = subprocess.run(argv + ["--stall-ms", "0"], capture_output=True, text=True)
    assert cli["stall_ms"] == 2000.0 and cli["all"]["classes"]["stall"]["rounds"] == 0
    assert refused.returncode == 2 and "--stall-ms 0" in refused.stderr


def test_gate_parts_carry_their_own_round_medians() -> None:
    """Two 600-s halves of decode rounds of 40 ms then 42 ms, each with one 600-ms Mix round and one 5-s stall (a
    round's time is the gap between the two lines after its own, dp_rounds' lag): with --parts 2 each part's medians
    are its own (decode-only 40 / 42 ms, mixed 600 ms; the stall left out as in the window's), the window's lie
    between, and the text prints each part's medians; a part without rounds has none."""
    # (kind, ms) a round; the round at times[j] takes ms[j]: times[j + 2] - times[j + 1]
    plan, times = [], [T, T + 0.04]

    def add(kind, ms):
        plan.append((kind, ms))
        times.append(times[-1] + ms / 1e3)

    for half, step in ((0, 40.0), (1, 42.0)):
        add("Mix", 600.0)
        add("Decode", 5000.0)
        while times[len(plan)] < T + 600.0 * (half + 1):
            add("Decode", step)
    lines = []
    for j, (kind, _) in enumerate(plan):
        for rank in (0, 1):
            if kind == "Mix":
                lines.append(batch(times[j] + 0.0005 * rank, "Mix", rank, new_seq=1, new_token=2560, running_req=11,
                                   queue_req=0))
            else:
                lines.append(batch(times[j] + 0.0005 * rank, "Decode", rank, running_req=10, queue_req=0))
    for j in (len(plan), len(plan) + 1):
        for rank in (0, 1):
            lines.append(batch(times[j] + 0.0005 * rank, "Decode", rank, running_req=10, queue_req=0))
    events = batch_log.parse_lines(lines)
    res = batch_log.gate_rounds(events, T, T + 1200.0, parts=2, stall_ms=3000.0)
    p0, p1 = (p["medians_ms"] for p in res["parts"])
    assert abs(p0["decode_only"] - 40.0) < 0.01 and abs(p1["decode_only"] - 42.0) < 0.01
    assert abs(p0["mixed"] - 600.0) < 0.01 and abs(p1["mixed"] - 600.0) < 0.01
    assert res["all"]["medians_ms"] == {"mixed": res["medians_ms"]["mixed"],
                                        "decode_only": res["medians_ms"]["decode_only"]}
    assert 40.0 <= res["medians_ms"]["decode_only"] <= 42.0
    assert [p["classes"]["stall"]["rounds"] for p in res["parts"]] == [1, 1]
    text = batch_log.render_gate(res, "x")
    assert "  medians mixed 600.0 ms / decode-only 40.000 ms" in text
    assert "  medians mixed 600.0 ms / decode-only 42.000 ms" in text
    empty = batch_log.gate_rounds(events, T, T + 1800.0, parts=3, stall_ms=3000.0)
    assert empty["parts"][2]["medians_ms"] == {"mixed": None, "decode_only": None}
    assert "  medians mixed - ms / decode-only - ms" in batch_log.render_gate(empty, "x")


def gate_bins_lines(t0, bins, bin_s=600.0):
    """Two ranks' batch lines of rounds from t0: per bin of bin_s (decode_ms, mix_ms), one Mix round of mix_ms then
    decode rounds of decode_ms to the bin's end (a round's time is the gap between the two lines after its own)."""
    plan, times = [], [t0, t0 + 0.04]
    for k, (step, mix) in enumerate(bins):
        plan.append(("Mix", mix))
        times.append(times[-1] + mix / 1e3)
        while times[len(plan)] < t0 + bin_s * (k + 1):
            plan.append(("Decode", step))
            times.append(times[-1] + step / 1e3)
    lines = []
    for j in range(len(plan) + 2):
        kind = plan[j][0] if j < len(plan) else "Decode"
        for rank in (0, 1):
            if kind == "Mix":
                lines.append(batch(times[j] + 0.0005 * rank, "Mix", rank, new_seq=1, new_token=2560, running_req=11,
                                   queue_req=0))
            else:
                lines.append(batch(times[j] + 0.0005 * rank, "Decode", rank, running_req=10, queue_req=0))
    return lines


def test_gate_compare_two_starts_bin_by_bin() -> None:
    """Two starts of three 600-s bins each, the second an hour later (another window, the same bins): A decodes in
    40 / 42 / 41 ms rounds with 600-ms Mix rounds, B in 40 / 41 / 41.5 ms with 590-ms ones. `gate --compare
    A=a.json B=b.json` over their `gate --json` (--parts 3) gives per part A minus B (decode-only 0 / +1 / -0.5,
    mixed +10), and after the one ramp part A longer in 1 of 2 decode-only parts, mean +0.25, sd sqrt(1.125), each
    side's own mean and sd; `--repeat` the RMS of the post-ramp differences (decode-only sqrt(0.625), mixed 10).
    Results of other bins, results without per-part medians, a log beside --compare, a log without --window and a
    ramp of every part are refused (exit 2)."""
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        bl = [sys.executable, str(HERE / "batch_log.py"), "gate"]
        runs = {}
        for name, t0, bins in (("a", T, ((40.0, 600.0), (42.0, 600.0), (41.0, 600.0))),
                               ("b", T + 3600.0, ((40.0, 590.0), (41.0, 590.0), (41.5, 590.0)))):
            log = d / f"{name}.log"
            log.write_text("".join(gate_bins_lines(t0, bins)))
            for parts in (3, 2):
                out = d / f"{name}-p{parts}.json"
                out.write_text(subprocess.run(bl + [str(log), "--window", f"{ts(t0)},{ts(t0 + 1800.0)}", "--parts",
                                                    str(parts), "--stall-ms", "3000", "--json"],
                                              capture_output=True, text=True, check=True).stdout)
            runs[name] = log
        a, b = d / "a-p3.json", d / "b-p3.json"
        cmp = [f"A={a}", f"B={b}"]
        text = subprocess.run(bl + ["--compare", *cmp], capture_output=True, text=True, check=True).stdout
        js = json.loads(subprocess.run(bl + ["--compare", *cmp, "--repeat", *cmp, "--json"], capture_output=True,
                                       text=True, check=True).stdout)
        rep = subprocess.run(bl + ["--repeat", *cmp, "--repeat", *cmp], capture_output=True, text=True,
                             check=True).stdout
        unlabeled = subprocess.run(bl + ["--compare", str(a), str(b)], capture_output=True, text=True,
                                   check=True).stdout
        other_bins = subprocess.run(bl + ["--compare", str(a), str(d / "b-p2.json")], capture_output=True, text=True)
        old = json.loads(b.read_text())
        for p in old["parts"]:
            del p["medians_ms"]
        (d / "old.json").write_text(json.dumps(old))
        no_medians = subprocess.run(bl + ["--compare", str(a), str(d / "old.json")], capture_output=True, text=True)
        with_log = subprocess.run(bl + [str(runs["a"]), "--compare", *cmp], capture_output=True, text=True)
        no_window = subprocess.run(bl + [str(runs["a"])], capture_output=True, text=True)
        ramp = subprocess.run(bl + ["--compare", *cmp, "--ramp-parts", "3"], capture_output=True, text=True)
    [c] = js["compare"]
    assert (c["a"], c["b"], c["parts"], c["part_s"], c["stall_ms"], c["ramp_parts"]) == ("A", "B", 3, 600.0, 3000.0, 1)
    rows = c["rows"]
    assert [r["part"] for r in rows] == ["window", "1/3", "2/3", "3/3"]
    assert [r["ramp"] for r in rows] == [False, True, False, False]
    for r, want in zip(rows[1:], (0.0, 1.0, -0.5)):
        assert abs(r["decode_only"]["a_minus_b"] - want) < 0.01
        assert abs(r["mixed"]["a_minus_b"] - 10.0) < 0.01
    s = c["post_ramp"]
    assert s["parts"] == ["2/3", "3/3"]
    assert (s["decode_only"]["n"], s["decode_only"]["a_longer"]) == (2, 1)
    assert abs(s["decode_only"]["mean"] - 0.25) < 0.01 and abs(s["decode_only"]["sd"] - 1.125 ** 0.5) < 0.01
    assert (s["mixed"]["n"], s["mixed"]["a_longer"]) == (2, 2) and abs(s["mixed"]["mean"] - 10.0) < 0.01
    assert abs(s["decode_only"]["own"]["a"]["mean"] - 41.5) < 0.01
    assert abs(s["decode_only"]["own"]["b"]["mean"] - 41.25) < 0.01
    assert abs(s["decode_only"]["own"]["a"]["sd"] - 0.5 ** 0.5) < 0.01
    assert js["repeats"]["pairs"] == ["A-B"] and js["repeats"]["decode_only"]["n"] == 2
    assert abs(js["repeats"]["decode_only"]["rms"] - 0.625 ** 0.5) < 0.01
    assert abs(js["repeats"]["mixed"]["rms"] - 10.0) < 0.01
    lines = text.splitlines()
    assert lines[0] == "## gate compare A - B: round medians per part (3 parts of 600 s, --stall-ms 3000; the first 1 the ramp)"
    assert lines[3].startswith("| window | ")
    assert lines[4] == "| 1/3 (ramp) | 40.000 | 40.000 | +0.000 | 600.0 | 590.0 | +10.0 |"
    assert lines[5] == "| 2/3 | 42.000 | 41.000 | +1.000 | 600.0 | 590.0 | +10.0 |"
    assert lines[6] == "| 3/3 | 41.000 | 41.500 | -0.500 | 600.0 | 590.0 | +10.0 |"
    assert "A - B after the ramp (parts 2-3/3): decode-only A longer in 1 of 2, mean +0.250 ms, sd 1.061" in text
    assert "A - B after the ramp (parts 2-3/3): mixed A longer in 2 of 2, mean +10.000 ms, sd 0.000" in text
    assert "A own after the ramp: decode-only mean 41.500, sd 0.707; mixed mean 600.000, sd 0.000" in text
    assert rep.strip() == ("## gate repeats A-B A-B, after the first 1 part(s): RMS decode-only 0.791 ms, mixed "
                           "10.00 ms (n=4)")
    assert unlabeled.splitlines()[0].startswith("## gate compare a-p3 - b-p3: ")
    for r, word in ((other_bins, "parts"), (no_medians, "no round medians"), (with_log, "not a log"),
                    (no_window, "required: --window"), (ramp, "--ramp-parts 3")):
        assert r.returncode == 2 and r.stdout == "" and word in r.stderr and "Traceback" not in r.stderr, r.stderr


EQUAL_WORK = HERE / "fixtures" / "equal-work"
EQUAL_WORK_DECODE_GROUPS = (
    ("85-128", "dec-g88-c128k-256k,dec-g92-c128k-256k,dec-g96-c128k-256k,dec-g128-c128k-256k"),
    ("77-84", "dec-g80-c128k-256k,dec-g84-c128k-256k"),
    ("49-76", "dec-g64-c128k-256k,dec-g72-c128k-256k,dec-g76-c128k-256k"),
    ("17-48", "dec-g32-c64k-128k,dec-g32-c128k-256k,dec-g48-c64k-128k,dec-g48-c128k-256k"),
    ("all", "dec-g32-c64k-128k,dec-g32-c128k-256k,dec-g48-c64k-128k,dec-g48-c128k-256k,dec-g64-c128k-256k,"
            "dec-g72-c128k-256k,dec-g76-c128k-256k,dec-g80-c128k-256k,dec-g84-c128k-256k,dec-g88-c128k-256k,"
            "dec-g92-c128k-256k,dec-g96-c128k-256k,dec-g128-c128k-256k"))


def test_gate_equal_work_weighs_bin_medians_by_the_reference_runs_rounds() -> None:
    """gate_equal_work by hand: bins k1 (A 10 ms, B 11 ms, R 100 rounds), k2 (A 20, B 19.5, R 300) and k3, which B
    holds in 99 rounds (under --min-rounds 100, so left out of every pair, also of the repeat that holds it in more):
    A - B = (100 x -1 + 300 x 0.5) / 400 = +0.125 ms; the repeat pairs C - A (+0.2 in both bins) and A - C give
    RMS 0.2; a group naming only k3 has no bins. A mix kind of a step-kinds run is not a decode bin."""
    runs = {"A": {"k1": (100, 10.0), "k2": (300, 20.0), "k3": (500, 30.0)},
            "B": {"k1": (190, 11.0), "k2": (310, 19.5), "k3": (99, 30.0)},
            "C": {"k1": (80, 10.2), "k2": (280, 20.2), "k3": (400, 31.0)}}
    res = batch_log.gate_equal_work(runs, [("A", "B")], [("C", "A"), ("A", "C")], "A",
                                    [("both", ["k1", "k2", "k3"]), ("k3", ["k3"])])
    assert res["weighed_bins"] == ["k1", "k2"]
    assert res["groups"][0]["left_out"] == ["k3"] and res["groups"][1]["left_out"] == ["k3"]
    d = res["compare"][0]["groups"]["both"]
    assert [(t["bin"], t["n_ref"]) for t in d["terms"]] == [("k1", 100), ("k2", 300)]
    assert abs(d["weighted_ms"] - 0.125) < 1e-12 and d["sum_n"] == 400
    assert res["compare"][0]["groups"]["k3"]["weighted_ms"] is None
    [rep, rep3] = res["repeats"]
    assert [p["pair"] for p in rep["pairs"]] == ["C-A", "A-C"] and abs(rep["rms_ms"] - 0.2) < 1e-9
    assert rep3["rms_ms"] is None and rep3["n"] == 0
    doc = {"labels": ["x"], "runs": [{"kinds": {"dec-g8-c0k-32k": {"class": "decode", "rounds": 5,
                                                                    "step_ms": {"median": 9.0}},
                                                 "mix-d0-19-c0k-32k": {"class": "mixed", "rounds": 5,
                                                                       "step_ms": {"median": 99.0}}}}]}
    assert batch_log.equal_work_bins(doc, "x", "decode") == {"dec-g8-c0k-32k": (5, 9.0)}
    assert d["share_of_window"] is None
    # with the weights run's window: sum n x delta (50 ms) over its 10 s is 0.5 % of it (r3-final's first-order split)
    timed = batch_log.gate_equal_work(runs, [("A", "B")], None, "A", window_s=10.0)
    shared = timed["compare"][0]["groups"]["all"]
    assert abs(shared["sum_n_delta"] - 50.0) < 1e-9 and abs(shared["share_of_window"] - 0.005) < 1e-12
    assert "50.0 ms over A's 10 s window = +0.500 %" in batch_log.render_gate_equal_work(timed, ["A", "B"])
    import pytest
    with pytest.raises(ValueError):
        batch_log.gate_equal_work(runs, [("A", "B")], None, "A", window_s=0)


def test_gate_equal_work_pool_of_repeats() -> None:
    """--pool NAME=R1,...: (a) a pool of one run gives the --compare figures of that run, term by term; (b) with every
    bin pooled, S - pool = the mean of S - R_i (to 1e-9); (c) a bin one member holds under --min-rounds is left out
    of the pool and listed. By hand, S against R1, R2, R3 over k1 (S 10.0, R 10.3 / 10.1 / 10.2, weights S 100
    rounds) and k2 (S 20.0, R 19.4 / 19.7 / 19.4, 300 rounds): the pool's medians 10.2 and 19.5, S - pool =
    (100 x -0.2 + 300 x 0.5) / 400 = +0.325 ms; S - R_i = +0.375, +0.2, +0.4 (mean 0.325). The members' pairs
    R1-R2 (100 x 0.2 + 300 x -0.3) / 400 = -0.175, R1-R3 +0.025, R2-R3 +0.2: RMS sqrt((0.030625 + 0.000625 + 0.04)
    / 3) = 0.154110, SE = 0.154110 / sqrt(2) x sqrt(4/3) = 0.125831 ms. (d): without --pool no "pools" key."""
    runs = {"S": {"k1": (100, 10.0), "k2": (300, 20.0), "k3": (200, 30.0)},
            "R1": {"k1": (110, 10.3), "k2": (310, 19.4), "k3": (210, 30.5)},
            "R2": {"k1": (120, 10.1), "k2": (320, 19.7), "k3": (99, 30.1)},
            "R3": {"k1": (130, 10.2), "k2": (330, 19.4), "k3": (230, 30.2)}}
    # (a) a pool of one
    one = batch_log.gate_equal_work(runs, [("S", "P")], None, "S", pools=[("P", ["R1"])])
    ref = batch_log.gate_equal_work(runs, [("S", "R1")], None, "S")
    assert "pools" not in ref and one["weighed_bins"] == ref["weighed_bins"] == ["k1", "k2", "k3"]
    g1, g0 = one["compare"][0]["groups"]["all"], ref["compare"][0]["groups"]["all"]
    assert [(t["bin"], t["n_ref"], t["y_ms"], t["delta_ms"]) for t in g1["terms"]] == \
        [(t["bin"], t["n_ref"], t["y_ms"], t["delta_ms"]) for t in g0["terms"]]
    assert g1["weighted_ms"] == g0["weighted_ms"]
    pp = one["compare"][0]["pools"][0]
    assert (pp["name"], pp["n"], pp["groups"]["all"]["rms_ms"], pp["groups"]["all"]["se_ms"]) == ("P", 1, None, None)
    # (b) every bin pooled (k1, k2 only, where all three hold 100 rounds or more)
    two = {k: {b: v for b, v in r.items() if b != "k3"} for k, r in runs.items()}
    res = batch_log.gate_equal_work(two, [("S", "REP")], None, "S", pools=[("REP", ["R1", "R2", "R3"])])
    d = res["compare"][0]["groups"]["all"]
    assert abs(d["weighted_ms"] - 0.325) < 1e-12
    assert [round(t["y_ms"], 9) for t in d["terms"]] == [10.2, 19.5]
    each = [batch_log.gate_equal_work(two, [("S", r)], None, "S")["compare"][0]["groups"]["all"]["weighted_ms"]
            for r in ("R1", "R2", "R3")]
    assert [round(x, 9) for x in each] == [0.375, 0.2, 0.4] and abs(d["weighted_ms"] - sum(each) / 3) < 1e-9
    ps = res["compare"][0]["pools"][0]["groups"]["all"]
    assert [round(p["weighted_ms"], 9) for p in ps["pairs"]] == [-0.175, 0.025, 0.2] and ps["n_pairs"] == 3
    assert abs(ps["rms_ms"] - 0.154110) < 1e-6 and abs(ps["se_ms"] - 0.125831) < 1e-6
    assert res["pools"] == [{"name": "REP", "members": ["R1", "R2", "R3"], "left_out": []}]
    # (c) k3: R2 holds 99 rounds, so the pool leaves it out and lists it; S - REP weighs k1, k2 as in (b)
    res = batch_log.gate_equal_work(runs, [("S", "REP")], None, "S", pools=[("REP", ["R1", "R2", "R3"])])
    assert res["weighed_bins"] == ["k1", "k2"] and "k3" not in res["medians"]["REP"]
    assert res["pools"][0]["left_out"] == [["k3", [210, 99, 230]]]
    assert abs(res["compare"][0]["groups"]["all"]["weighted_ms"] - 0.325) < 1e-12
    text = batch_log.render_gate_equal_work(res, ["S", "REP", "R1", "R2", "R3"])
    assert "pool REP = mean of R1, R2, R3: left out (a member under 100 rounds): k3 (R1 210, R2 99, R3 230)" in text
    assert ("S - REP, all (weights S): (100 x (-0.200) + 300 x (+0.500)) / 400 = 130.0 / 400 = **+0.325 ms a "
            "decode-only pass**; pool REP of 3: members' pair RMS 0.154 ms (n=3), SE = RMS / sqrt(2) x sqrt(1 + 1/3) "
            "= **0.126 ms**") in text
    assert "| k1 | 10.000 (100) | 10.200 (360) | 10.300 (110) | 10.100 (120) | 10.200 (130) |" in text
    for bad, msg in (([("REP", ["R1", "R9"])], "no run labelled R9"), ([("S", ["R1"])], "the name of a run already"),
                     ([("REP", ["R1", "R1"])], "distinct members")):
        try:
            batch_log.gate_equal_work(runs, [("S", "REP")], None, "S", pools=bad)
        except ValueError as e:
            assert msg in str(e)
        else:
            raise AssertionError(f"--pool {bad}: no ValueError")


def test_gate_equal_work_pool_on_the_command_line(tmp_path) -> None:
    """gate --equal-work decode --pool REP=r1=F,r2=F --compare s=F REP: the pool's name is a --compare side, its
    members are read as [LABEL=]PATH; the output without --pool is byte-identical to before; --pool without
    --equal-work exits 2."""
    kinds = lambda meds: {"class": "decode", "rounds": 500, "step_ms": {"median": meds}}  # noqa: E731
    doc = {"labels": ["s", "r1", "r2"], "runs": [{"kinds": {"dec-g8-c0k-32k": kinds(10.0)}},
                                                  {"kinds": {"dec-g8-c0k-32k": kinds(10.4)}},
                                                  {"kinds": {"dec-g8-c0k-32k": kinds(10.0)}}]}
    f = tmp_path / "kinds.json"
    f.write_text(json.dumps(doc))
    bl = [sys.executable, str(HERE / "batch_log.py"), "gate", "--equal-work", "decode", "--weights", f"s={f}"]
    out = subprocess.run(bl + ["--compare", f"s={f}", "REP", "--pool", f"REP=r1={f},r2={f}"], capture_output=True,
                         text=True, check=True).stdout
    assert "| decode-only kind | s | REP | r1 | r2 |" in out
    assert ("s - REP, all (weights s): (500 x (-0.200)) / 500 = -100.0 / 500 = **-0.200 ms a decode-only pass**; "
            "pool REP of 2: members' pair RMS 0.400 ms (n=1), SE = RMS / sqrt(2) x sqrt(1 + 1/2) = **0.346 ms**") in out
    plain = subprocess.run(bl + ["--compare", f"s={f}", f"r1={f}"], capture_output=True, text=True, check=True).stdout
    assert plain == ("## gate equal-work decode: pass medians ms (rounds), weights s; bins where s, r1 hold at least "
                     "100 rounds\n| decode-only kind | s | r1 |\n|---|---|---|\n| dec-g8-c0k-32k | 10.000 (500) | "
                     "10.400 (500) |\ns - r1, all (weights s): (500 x (-0.400)) / 500 = -200.0 / 500 = **-0.400 ms a "
                     "decode-only pass**\n")
    bad = subprocess.run([sys.executable, str(HERE / "batch_log.py"), "gate", "--pool", f"REP=r1={f}"],
                         capture_output=True, text=True)
    assert bad.returncode == 2 and "--pool go with --equal-work" in bad.stderr


def test_gate_equal_work_reproduces_r5_pairs_figures_on_its_kept_points() -> None:
    """gate --equal-work on fixtures/equal-work (README: e2e_decompose.py --step-kinds --out-json and itl-budget
    --out-json of the kept points r5-pair-a, r5-pair-b, r5-gate-c, r3-night-b/-h1/-h2 over their 2,400-s profiles,
    cut to the bins this mode reads). At --median-decimals 1 (the medians as the tables print them) it gives the
    figures r5-pair computed from those printed tables: b - a decode-only at equal rows -0.475 / -0.334 / -0.500 /
    -0.603 ms by request bin and -0.453 over all, the repeats' RMS 0.098 / 0.134 / 0.087 and 0.005 over all; Mix at
    equal summed prompt tokens (bins from 131,072) +0.641, the repeats' RMS 1.865. Unrounded: decode-only -0.481
    (repeat RMS 0.023), Mix +0.638 (RMS 1.849). Unknown labels, a missing --weights, a log beside --equal-work, its
    options without it and a Mix group of names exit 2."""
    bl = [sys.executable, str(HERE / "batch_log.py"), "gate"]
    sk = EQUAL_WORK / "step-kinds-fine-pair.json"
    groups = [x for name, ks in EQUAL_WORK_DECODE_GROUPS for x in ("--group", f"{name}={ks}")]
    reps = ["--repeat", f"r3n-h1-2400={sk}", f"r3n-b={sk}", "--repeat", f"r3n-h2-2400={sk}", f"r3n-b={sk}",
            "--repeat", f"r3n-h2-2400={sk}", f"r3n-h1-2400={sk}"]
    dec = bl + ["--equal-work", "decode", "--weights", f"a={sk}", "--compare", f"b={sk}", f"a={sk}", *reps, *groups]
    text = subprocess.run(dec + ["--median-decimals", "1"], capture_output=True, text=True, check=True).stdout
    for group, value in (("85-128", "-0.475"), ("77-84", "-0.334"), ("49-76", "-0.500"), ("17-48", "-0.603"),
                         ("all", "-0.453")):
        assert any(x.startswith(f"b - a, {group} (weights a): ") and x.endswith(f"**{value} ms a decode-only pass**")
                   for x in text.splitlines()), (group, text)
    assert ("b - a, all (weights a): (2,949 x (-0.7) + 809 x (-0.4) + 1,547 x (-0.6) + 1,122 x (-0.5) + 1,119 x "
            "(-0.5) + 5,181 x (-0.5) + 6,460 x (-0.2) + 5,798 x (-0.4) + 4,727 x (-0.4) + 2,938 x (-0.6) + 3,366 x "
            "(-0.6)) / 36,016 = -16,311.5 / 36,016 = **-0.453 ms a decode-only pass**") in text
    for group, rms in (("85-128", "0.098"), ("77-84", "0.134"), ("17-48", "0.087"), ("all", "0.005")):
        assert any(x.startswith(f"repeats, {group} (weights a): ") and x.endswith(f"RMS **{rms} ms** (n=3)")
                   for x in text.splitlines()), (group, text)
    assert ("repeats, all (weights a): r3n-h1-2400-r3n-b +0.001, r3n-h2-2400-r3n-b +0.006, "
            "r3n-h2-2400-r3n-h1-2400 +0.005; RMS **0.005 ms** (n=3)") in text
    assert "group 49-76: left out (under 100 rounds in a, b): dec-g64-c128k-256k, dec-g72-c128k-256k" in text
    assert "| dec-g128-c128k-256k | 36.7 (2,570) | 37.3 (3,366) | 37.1 (3,631) |" not in text  # no r5g-c here
    full = json.loads(subprocess.run(dec + ["--json"], capture_output=True, text=True, check=True).stdout)
    assert abs(full["compare"][0]["groups"]["all"]["weighted_ms"] - (-0.4805)) < 0.0005
    assert abs(full["repeats"][-1]["rms_ms"] - 0.0228) < 0.0005
    itl = {s: EQUAL_WORK / f"itl-{s}.json" for s in ("a", "b", "gc", "nb", "nh1", "nh2")}
    mix = bl + ["--equal-work", "mix", "--weights", f"a={itl['a']}", "--compare", f"b={itl['b']}", f"a={itl['a']}",
                "--repeat", f"nh1={itl['nh1']}", f"nb={itl['nb']}", "--repeat", f"nh2={itl['nh2']}", f"nb={itl['nb']}",
                "--repeat", f"nh2={itl['nh2']}", f"nh1={itl['nh1']}", "--group", "ge131072=131072,163840,196608,229376"]
    text = subprocess.run(mix + ["--median-decimals", "1"], capture_output=True, text=True, check=True).stdout
    assert ("b - a, ge131072 (weights a): (217 x (+1.7) + 533 x (+0.1) + 650 x (+1.1) + 444 x (+0.1)) / 1,844 = "
            "1,181.6 / 1,844 = **+0.641 ms a Mix pass**") in text
    assert ("repeats, ge131072 (weights a): nh1-nb +1.294, nh2-nb +2.638, nh2-nh1 +1.344; RMS **1.865 ms** (n=3)"
            in text)
    assert "| 229,376 | 602.5 (420) | 602.4 (444) | 611.2 (276) | 613.6 (291) | 615.0 (292) |" in text
    full = json.loads(subprocess.run(mix + ["--json"], capture_output=True, text=True, check=True).stdout)
    assert abs(full["compare"][0]["groups"]["ge131072"]["weighted_ms"] - 0.6381) < 0.0005
    assert abs(full["repeats"][0]["rms_ms"] - 1.8493) < 0.0005
    bad = (
        (bl + ["--equal-work", "decode", "--weights", f"z={sk}", "--compare", f"b={sk}", f"a={sk}"], "no run labelled z"),
        (bl + ["--equal-work", "decode", "--compare", f"b={sk}", f"a={sk}"], "--weights"),
        (bl + [str(sk), "--equal-work", "decode", "--weights", f"a={sk}", "--compare", f"b={sk}", f"a={sk}"],
         "not a log"),
        (bl + ["--compare", f"b={sk}", f"a={sk}", "--group", "x=k"], "go with --equal-work"),
        (mix + ["--group", "x=dec-g88-c128k-256k"], "lower edge"),
        (bl + ["--equal-work", "mix", "--weights", f"a={sk}", "--compare", f"b={sk}", f"a={sk}"], "no mix_fit"),
    )
    for argv, word in bad:
        r = subprocess.run(argv, capture_output=True, text=True)
        assert r.returncode == 2 and r.stdout == "" and word in r.stderr and "Traceback" not in r.stderr, r.stderr


def test_gate_window_without_rounds_is_an_error_naming_it() -> None:
    """A window that holds none of the log's rounds (e.g. a local clock read as UTC) exits 3 with one line naming the
    window and the span of the log's round lines, not a TypeError from formatting a None share; JSON alike."""
    lines, t = [], T
    for i in range(4):
        for rank in (0, 1):
            lines.append(batch(t + 0.001 * rank, "Mix" if i == 0 else "Decode", rank, new_seq=1 if i == 0 else 0,
                               new_token=2560 if i == 0 else 0, running_req=10, queue_req=0))
        t += 0.1
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "server.stderr.log"
        log.write_text("".join(lines))
        argv = [sys.executable, str(HERE / "batch_log.py"), "gate", str(log), "--window",
                f"{ts(T - 7200)},{ts(T - 3600)}", "--parts", "1"]
        text = subprocess.run(argv, capture_output=True, text=True)
        js = subprocess.run(argv + ["--json"], capture_output=True, text=True)
        ok = subprocess.run(argv[:-4] + ["--window", f"{ts(T)},{ts(t + 1)}", "--parts", "1"], capture_output=True,
                            text=True, check=True)
    for r in (text, js):
        assert r.returncode == 3 and r.stdout == "" and "Traceback" not in r.stderr
        [line] = r.stderr.splitlines()
        assert line == (f"batch_log.py gate: window {batch_log._utc(T - 7200)},{batch_log._utc(T - 3600)} holds no "
                        f"rounds of {log}; its 8 Prefill/Mix/Decode lines run {batch_log._utc(T)} to "
                        f"{batch_log._utc(T + 0.301)}")
    assert "decode-only time share" in ok.stdout


def test_gate_replays_the_prefill_delay_gate_and_classifies_decode_only_rounds() -> None:
    """Two ranks under the 10/16 gate. Round 0 is a Mix round in which rank 1's last prompt ends in a partial chunk and
    its queue is empty; the next 10 rounds decode only (rank 1's queue stays empty through round 3, so round 1, the ALL
    point at counter 0, votes from a blocker: all-blocked-empty-queue; rounds 2-10, counters 1-9, are no attempt point
    whoever has work: interval-wait) until the ALL point at counter 10 opens. The next drain keeps rank 1 empty for 16
    rounds (the ALL points at 0 and 10 all-blocked, the 14 rounds between them interval-wait) until the ANY point at 16.
    The last round follows a full-budget chunk on both ranks (a resident chunk), so the ALL point at counter 0 passes
    from the lines, yet nobody extends: opened-no-extend. With --single-round the counter-0 rounds while ranks decode
    are no ALL point: interval-wait. Prompt tokens a Mix round: #new-token less 6 verify rows per decode row."""
    lines, t, k = [], T, 0

    def rnd(kinds, q1, tok1=2560, q0=5):
        nonlocal t, k
        for rank, kind, q, tok in ((0, kinds[0], q0, 2560), (1, kinds[1], q1, tok1)):
            if kind == "Mix":
                lines.append(batch(t + 0.001 * rank, "Mix", rank, new_seq=1, new_token=tok, running_req=11,
                                   queue_req=q, cached_token=50000 if rank == 0 else 0))
            else:
                lines.append(batch(t + 0.001 * rank, "Decode", rank, running_req=10, queue_req=q))
        t += 0.1
        k += 1

    rnd(("Mix", "Mix"), 0, tok1=1000)
    for i in range(1, 11):
        rnd(("Decode", "Decode"), 0 if i <= 3 else 1)
    rnd(("Mix", "Mix"), 0, tok1=900)
    for _ in range(16):
        rnd(("Decode", "Decode"), 0)
    rnd(("Mix", "Mix"), 1, tok1=2560)
    rnd(("Decode", "Decode"), 1)
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "server.stderr.log"
        log.write_text("".join(lines))
        out = subprocess.run([sys.executable, str(HERE / "batch_log.py"), "gate", str(log), "--window",
                              f"{ts(T)},{ts(t + 1)}", "--verify-rows", "6", "--max-batch", "168", "--parts", "1",
                              "--json"], capture_output=True, text=True, check=True)
        text = subprocess.run([sys.executable, str(HERE / "batch_log.py"), "gate", str(log), "--window",
                               f"{ts(T)},{ts(t + 1)}", "--verify-rows", "6"], capture_output=True, text=True,
                              check=True).stdout
        single = subprocess.run([sys.executable, str(HERE / "batch_log.py"), "gate", str(log), "--window",
                                 f"{ts(T)},{ts(t + 1)}", "--verify-rows", "6", "--parts", "1", "--single-round",
                                 "--json"], capture_output=True, text=True, check=True)
    res = json.loads(out.stdout)
    a = res["all"]
    assert res["budget"] == 2560 and res["parts"] == []
    assert a["rounds"] == 30 and a["classes"]["mixed"]["rounds"] == 3 and a["classes"]["decode_only"]["rounds"] == 27
    causes = {name: v["rounds"] for name, v in a["causes"].items()}
    assert causes == {"no-prefill-work": 0, "all-blocked-empty-queue": 1 + 2, "interval-wait": 9 + 14, "kv-watermark": 0,
                      "batch-full": 0, "opened-no-extend": 1}
    one = json.loads(single.stdout)
    assert one["single_round"] is True and res["single_round"] is False
    assert {name: v["rounds"] for name, v in one["all"]["causes"].items()} == {
        "no-prefill-work": 0, "all-blocked-empty-queue": 1, "interval-wait": 10 + 15 + 1, "kv-watermark": 0,
        "batch-full": 0, "opened-no-extend": 0}
    runs = a["decode_only_runs"]
    assert runs["n"] == 2 and runs["ended_at"] == {"all": 1, "any": 1} and runs["length_hist"] == {"10": 1, "16": 1}
    assert a["per_rank"]["1"]["sole_blocker_rounds"] == 3 and a["per_rank"]["0"]["blocked_decode_only_rounds"] == 0
    pe = a["prompt_entry"]
    assert pe["mix_decode_rows_median"] == 10
    assert abs(pe["prompt_tokens_per_rank_per_mix_round"] - ((2560 - 60) * 3 + (1000 - 60) + (900 - 60) + (2560 - 60)) / 6) < 1e-9
    assert a["per_rank"]["0"]["first_chunks_with_hit"] == 3 and a["per_rank"]["1"]["first_chunks_with_hit"] == 0
    assert "| all-blocked-empty-queue | 3 |" in text and "ended at {'all': 1, 'any': 1}" in text
    # waiting prompts above the 0.9 KV watermark do not vote: kv-watermark (the first round has no previous lines)
    hi = [batch(T + 0.1 * i + 0.001 * r, "Decode", r, running_req=10, queue_req=2).replace(
        "#queue-req", "page ratio: 0.95, #queue-req") for i in range(3) for r in (0, 1)]
    kv = batch_log.gate_rounds(batch_log.parse_lines(hi), T, T + 1, parts=1)["all"]["causes"]
    assert kv["kv-watermark"]["rounds"] == 2 and kv["no-prefill-work"]["rounds"] == 1


def test_gate_between_attempt_points_is_interval_wait() -> None:
    """ALL = ANY = 14 (r3-trace3's gate): after a Mix round rank 1 decodes with an empty queue while rank 0 holds
    waiting prompts, for 14 decode-only rounds (counters 0-13) until the ANY point at 14 opens. Rounds 1-13 are no
    attempt point: interval-wait, whoever blocks; the round at counter 0 is the ALL point the blocker fails
    (all-blocked-empty-queue), and with --single-round it is no ALL point while the ranks decode (interval-wait). The
    run ends at the counter-14 round, both ALL and ANY point, which reads the ANY rule."""
    lines, t = [], T
    for i in range(16):
        kind = "Mix" if i in (0, 15) else "Decode"
        for rank in (0, 1):
            if kind == "Mix":
                lines.append(batch(t + 0.001 * rank, "Mix", rank, new_seq=1, new_token=900, running_req=11,
                                   queue_req=4 if rank == 0 else 0))
            else:
                lines.append(batch(t + 0.001 * rank, "Decode", rank, running_req=10, queue_req=4 if rank == 0 else 0))
        t += 0.1
    events = batch_log.parse_lines(lines)
    plain = batch_log.gate_rounds(events, T, t, attempt=14, any_interval=14, budget=2560, parts=1)["all"]
    one = batch_log.gate_rounds(events, T, t, attempt=14, any_interval=14, budget=2560, parts=1, single_round=True)["all"]
    assert plain["classes"]["decode_only"]["rounds"] == 14
    nonzero = lambda r: {k: v["rounds"] for k, v in r["causes"].items() if v["rounds"]}  # noqa: E731
    assert nonzero(plain) == {"all-blocked-empty-queue": 1, "interval-wait": 13}
    assert nonzero(one) == {"interval-wait": 14}
    assert plain["decode_only_runs"]["ended_at"] == {"any": 1} and plain["decode_only_runs"]["length_hist"] == {"14": 1}
    assert plain["per_rank"]["1"]["sole_blocker_rounds"] == 1 and one["per_rank"]["1"]["sole_blocker_rounds"] == 0


MEMORY_FIXTURE = HERE / "fixtures" / "memory-log" / "tp2-dump-cut.log"


def test_memory_records_parse_and_decompose_at_the_peak() -> None:
    """batch_log.py memory on a real --memory-log log cut at its abort (fixtures/memory-log): every term of the
    decomposition sums to device used, the device-used peak is the last step before the abort on both ranks, and the
    records before it climb."""
    recs = batch_log.load_memory_records([MEMORY_FIXTURE])
    assert [r["record"] for r in recs].count("static") == 2
    assert [r["record"] for r in recs].count("step") == 20
    assert [r["record"] for r in recs].count("dump") == 4
    res = batch_log.memory_summary(recs, before=3)
    assert sorted(res) == [0, 1]
    for rank in (0, 1):
        peak = res[rank]["peak_device_used"]
        assert peak["step"] == 15 and peak["kind"] == "prefill" and peak["extend_tokens"] == 16384
        dec = peak["decomposition"]
        assert dec["check_sum"] == dec["device_used"] == peak["device_used"]
        assert dec["kv_arena"] == 101261260800 and dec["fixed_workspace"] == 7243972872
        assert [r["step"] for r in res[rank]["before_peak"]] == [12, 13, 14, 15]
        assert res[rank]["allocator"]["retries"]["last"] == 0 and res[rank]["allocator"]["ooms"]["first_rose_step"] is None
        assert [d["n"] for d in res[rank]["dumps"]] == [1, 8]
        assert res[rank]["peak_reserved"]["decomposition"]["check_sum"] == res[rank]["peak_reserved"]["decomposition"]["device_used"]
    # rank 0's device-used peak: the watchdog's lowest free between records (0.63 GiB) is above the record's own
    assert res[0]["peak_device_used"]["device_used"] == 309220868096 - 675282944
    assert res[0]["peak_device_used"]["decomposition"]["weights"] == 7302617728 + 517897352
    assert res[1]["peak_device_used"]["decomposition"]["weights"] == 0
    # serving allocated 131,623,936 B more than at its start; the summary's weights miss 139 GiB (startup_rest)
    dec0 = res[0]["peak_device_used"]["decomposition"]
    assert dec0["working_since_start"] == 265680008192 - 265548384256
    assert dec0["startup_rest"] == 265548384256 - 7302617728 - 517897352 - 101261260800 - 7243972872 - 74752
    assert "torch_working" not in dec0
    # fragmentation (reserved - allocated) at the peak: 33.00 GiB on rank 0
    assert round(res[0]["peak_device_used"]["decomposition"]["fragmentation"] / 2**30, 2) == 33.0
    # weights_loaded, when the static record has it, replaces the summary's weights, and weights_allocated both
    static = dict(res[0]["static"], weights_loaded=150 * 2**30, draft_weights_loaded=2**30)
    last = [r for r in recs if r["record"] == "step" and r["rank"] == 0][-1]
    assert batch_log.memory_decompose(last, static)["weights"] == 151 * 2**30
    static.update(weights_allocated=140 * 2**30, draft_weights_allocated=2 * 2**30)
    dec = batch_log.memory_decompose(last, static)
    assert dec["weights"] == 142 * 2**30 and dec["check_sum"] == dec["device_used"]


def test_memory_decomposition_names_a_watchdog_peak_approximate() -> None:
    """A device-used peak read from the watchdog (the fixture's rank 0, its record's own reading lowered) pairs two
    moments: the decomposition keeps its terms and sum, says so (used_from watchdog) and splits outside_other into the
    record's remainder and what the device gained before the watchdog's reading (r16-hour1: 75.64 GiB of
    outside_other, 8-10 GiB at the record)."""
    recs = batch_log.load_memory_records([MEMORY_FIXTURE])
    # rank 0's last step as r16-hour1's ranks read: the record's own device used 70 GiB below the watchdog's
    last = max((r for r in recs if r["record"] == "step" and r["rank"] == 0), key=lambda r: r["step"])
    two = [dict(r, device_used=r["device_used"] - 70 * 2**30) if r is last else r for r in recs]
    res = batch_log.memory_summary(two, before=2)
    dec0 = res[0]["peak_device_used"]["decomposition"]
    assert dec0["used_from"] == "watchdog" and dec0["between_records"] == 70 * 2**30
    assert dec0["outside_other_at_record"] + dec0["between_records"] == dec0["outside_other"]
    assert dec0["check_sum"] == dec0["device_used"] == batch_log.memory_used(last)  # the same terms and sum as before
    before = batch_log.memory_summary(recs)[0]["peak_device_used"]["decomposition"]
    assert {k: v for k, v in dec0.items() if k not in batch_log.MEMORY_DECOMPOSE_NOTES} == \
        {k: v for k, v in before.items() if k not in batch_log.MEMORY_DECOMPOSE_NOTES}  # no term changed
    dec1 = res[1]["peak_device_used"]["decomposition"]
    assert dec1["used_from"] == "record" and "between_records" not in dec1
    assert [res[r]["peak_reserved"]["decomposition"]["used_from"] for r in (0, 1)] == ["watchdog", "record"]
    text = batch_log.render_memory(res)
    assert "  approximate: device used is the watchdog's lowest free between records, the other terms the record's; " \
           "outside_other = " in text and "+ 70.00 the device gained before the watchdog's reading" in text
    assert "approximate" not in batch_log.render_memory(batch_log.memory_summary(recs))
    assert "fixed_workspace 6.75 is the startup budget's hold-back" in text


def test_memory_peaks_carry_the_extend_rows_context() -> None:
    """A record's extend_context_max / _sum (the extend rows' context before the step, TokenSpeed's MemoryStep) ride
    with the peaks and the rows before them; records without them (the fixture's) print as before."""
    recs = batch_log.load_memory_records([MEMORY_FIXTURE])
    res = batch_log.memory_summary(recs, before=2)
    assert res[0]["peak_device_used"]["extend_context_max"] is None
    text = batch_log.render_memory(res)
    assert "extend_context_max" not in text and "context max" not in text
    ctx = [dict(r, extend_context_max=32768 * (r["step"] % 3), extend_context_sum=65536) if r["record"] == "step" else r
           for r in recs]
    res = batch_log.memory_summary(ctx, before=2)
    p = res[1]["peak_device_used"]
    assert (p["extend_context_max"], p["extend_context_sum"]) == (0, 65536)
    assert [r["extend_context_max"] for r in res[1]["before_peak"]] == [32768, 65536, 0]
    text = batch_log.render_memory(res)
    assert "extend_tokens=16384 extend_context_max=0 extend_context_sum=65536 decode_rows=" in text
    assert "| context max 32768 sum 65536" in text
    line = "[ts] MemoryStep: t=1.0 rank=0 step=3 kind=prefill extend_tokens=32768 extend_context_max=32768 " \
           "extend_context_sum=32768 decode_rows=0"
    assert batch_log.parse_memory_line(line)["extend_context_max"] == 32768


def test_memory_timeline_bins_and_window() -> None:
    recs = batch_log.load_memory_records([MEMORY_FIXTURE])
    res = batch_log.memory_summary(recs, bin_s=10.0)
    bins = res[0]["timeline"]
    assert sum(b["steps"] for b in bins) == 10
    assert bins[-1]["device_used"][1] == res[0]["peak_device_used"]["device_used"]
    t15 = res[0]["peak_device_used"]["t"]
    windowed = batch_log.memory_summary(recs, start=t15 - 1.0, end=t15 + 1.0)
    assert windowed[0]["records"] == 3 and windowed[0]["peak_device_used"]["step"] == 15
    # the static record is kept whatever the window
    assert windowed[0]["static"]["kv_arena"] == 101261260800


def test_memory_cli_renders_each_rank_and_refuses_a_log_without_records() -> None:
    done = subprocess.run([sys.executable, str(HERE / "batch_log.py"), "memory", str(MEMORY_FIXTURE), "--before", "2"],
                          capture_output=True, text=True, check=True)
    out = done.stdout
    assert "== rank 0 (dp_rank 0): 10 step records" in out and "== rank 1 (dp_rank 0): 10 step records" in out
    assert "device-used peak: 2026-12-08T19:58:46.371010Z step 15 kind=prefill extend_tokens=16384" in out
    assert "fragmentation 33.00" in out and "= 287.36 (device used 287.36)" in out
    assert "startup_rest 138.97 + working_since_start 0.12" in out
    assert out.count("watchdog dump") == 4
    js = json.loads(subprocess.run([sys.executable, str(HERE / "batch_log.py"), "memory", str(MEMORY_FIXTURE), "--json"],
                                   capture_output=True, text=True, check=True).stdout)
    assert js["1"]["peak_device_used"]["step"] == 15
    with tempfile.TemporaryDirectory() as d:
        empty = Path(d) / "server.log"
        empty.write_text("[ts] no records\n")
        done = subprocess.run([sys.executable, str(HERE / "batch_log.py"), "memory", str(empty)],
                              capture_output=True, text=True)
        assert done.returncode == 1 and "no MemoryStep record" in done.stderr


def test_memory_table_one_row_a_rank_and_the_cli() -> None:
    """batch_log.py memory --table on the memory-log fixture: one row a rank with the reserved peak and its growth over
    the startup record, the device-used peak (the watchdog's reading on rank 0), minimum free = device total - that
    peak, the allocator counters and the dumps; the 'all' row spans the ranks; --json gives the same table."""
    recs = batch_log.load_memory_records([MEMORY_FIXTURE])
    res = batch_log.memory_summary(recs)
    table = batch_log.memory_table(res)
    for rank in (0, 1):
        r, x = table["ranks"][rank], res[rank]
        assert r["reserved_peak"] == x["peak_reserved"]["reserved_peak"]
        assert r["growth"] == x["peak_reserved"]["reserved_peak"] - x["static"]["reserved"]
        assert r["device_used_peak"] == x["peak_device_used"]["device_used"] and r["device_used_peak_step"] == 15
        assert r["min_free"] == x["peak_device_used"]["device_total"] - x["peak_device_used"]["device_used"]
        assert (r["retries"], r["ooms"], r["dumps"], r["records"]) == (0, 0, 2, 10)
    assert table["ranks"][0]["min_free"] == 675282944
    frees = sorted(table["ranks"][r]["min_free"] for r in (0, 1))
    assert table["all"]["min_free"] == tuple(frees) and frees[1] == 675282944
    assert table["all"]["dumps"] == (2, 2)
    done = subprocess.run([sys.executable, str(HERE / "batch_log.py"), "memory", str(MEMORY_FIXTURE), "--table"],
                          capture_output=True, text=True, check=True).stdout
    assert done.count("\n| 0 | 10 |") == 1 and "| 0.63 | 0 / 0 | 2 |" in done and done.splitlines()[-2].startswith("| all |")
    js = json.loads(subprocess.run([sys.executable, str(HERE / "batch_log.py"), "memory", str(MEMORY_FIXTURE), "--table",
                                    "--json"], capture_output=True, text=True, check=True).stdout)
    assert js["ranks"]["0"]["min_free"] == 675282944 and js["rule"] == batch_log.MEMORY_TABLE_RULE


STEPS_FIXTURE = HERE / "fixtures" / "step-makeup" / "r16-hour-steps.log"
STEPS_WINDOW = "2026-12-09T03:30:05.405Z,2026-12-09T03:30:08.000Z"


def steps_window():
    return tuple(batch_log.parse_time(t) for t in STEPS_WINDOW.split(","))


def test_step_makeup_counts_every_extend_row_and_bounds_the_cap() -> None:
    """batch_log.py step-makeup on three DP8 rounds of round 16's hour (fixtures/step-makeup): a Prefill step of one
    427-token request alone (not eligible for a cap), a Prefill round of 32,768 tokens a rank and a Mix round of 32,762
    prompt tokens and one decode row a rank; prompt tokens per step, extend rows per step (#new-seq) and, at T = 8192,
    exact capped steps where #new-seq x T < prompt tokens and bounds otherwise; MemoryStep records agree."""
    start, end = steps_window()
    events = batch_log.load_events([STEPS_FIXTURE])
    memory = batch_log.load_memory_records([STEPS_FIXTURE])
    res = batch_log.step_makeup(events, start, end, verify_rows=6, threshold=8192, memory=memory)
    a = res["all"]
    assert (a["steps"], a["steps_by_kind"], a["prompt_tokens"]) == (17, {"Prefill": 9, "Mix": 8}, 427 + 8 * 32768 + 8 * 32762)
    assert a["requests_a_step"]["hist"] == {"1": 6, "2": 4, "3": 2, "4": 3, "5": 2}
    assert a["prompt_tokens_a_step"]["median"] == 32762 and a["prompt_tokens_a_step"]["max"] == 32768
    th = a["threshold"]
    # capped exactly: #new-seq 1-3 at 32,7xx tokens (11 steps); undecided: #new-seq 4-5 (5); not: the 427-token step
    assert (th["capped_exact"], th["undecided"], th["not_capped_exact"]) == (11, 5, 1)
    assert th["capped_steps_bounds"] == [11, 16] and th["capped_requests_bounds"][0] == 11
    assert th["eligible_steps"] == 16 and th["steps_above_T"] == 16
    r2 = res["per_rank"]["2"]
    assert r2["steps"] == 3 and r2["threshold"]["capped_exact"] == 1 and r2["threshold"]["undecided"] == 1
    assert res["memory_check"]["all_equal"] and res["memory_check"]["per_rank"]["2"]["memory_extend_tokens"] == \
        427 + 32768 + 32762
    assert "capped_log" not in a
    # the Mix lines' prompt tokens are #new-token less 6 per decode row: 32,768 - 6
    assert sorted(batch_log.line_prompt_tokens(e, 6) for e in events if e["kind"] == "Mix") == [32762] * 8


def test_step_makeup_reads_capped_req_on_a_capped_log_and_the_cli() -> None:
    """A capped log's lines end with ', #capped-req: K' (the cap's server flag): capped steps are K >= 1 and capped
    requests sum K; the CLI renders the table and refuses a non-positive --threshold."""
    start, end = steps_window()
    text = STEPS_FIXTURE.read_text()
    capped_k = iter([0, 1, 1, 2, 0, 1, 3, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1])
    lines = [line.rstrip("\n") + f", #capped-req: {next(capped_k)}" if " batch. " in line else line.rstrip("\n")
             for line in text.splitlines()]
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "server.stderr.log"
        log.write_text("\n".join(lines) + "\n")
        res = batch_log.step_makeup(batch_log.load_events([log]), start, end, 6, None, None)
        cl = res["all"]["capped_log"]
        assert (cl["lines_with_field"], cl["capped_steps"], cl["capped_requests"]) == (17, 14, 17)
        assert res["all"]["requests_a_step"]["hist"] == {"1": 6, "2": 4, "3": 2, "4": 3, "5": 2}  # parsing unchanged
        out = subprocess.run([sys.executable, str(HERE / "batch_log.py"), "step-makeup", str(log), "--window",
                              STEPS_WINDOW, "--verify-rows", "6", "--threshold", "8192", "--log-utc-offset=-05:00"],
                             capture_output=True, text=True, check=True).stdout
        assert "| all | 17 | 0.819 | 30,862.8 / 32,762 / 32,762 / 32,768 / 32,768 | 2.47 / 1 / 2 / 4 / 5 | 14 / 17 | " \
               "T=8192: 11 / 5 -> [11, 16]; [11, 34] |" in out
        assert "MemoryStep check (extend tokens and rows per step, per rank, as multisets): equal on every rank" in out
        bad = subprocess.run([sys.executable, str(HERE / "batch_log.py"), "step-makeup", str(log), "--window",
                              STEPS_WINDOW, "--threshold", "0"], capture_output=True, text=True)
        assert bad.returncode == 2 and "--threshold 0" in bad.stderr


def test_prefix_share_headline_sums_window_edges_and_decode_lines() -> None:
    """Prefill + Mix lines in [T+10, T+70) of the profiling phase: 15,000 new, 135,000 cached, share 0.9, 125 tok/s/GPU
    over 2 GPUs. The lines at T+9.999 and T+70.001 and the Decode lines (with #new-token) are not read; the warm-up and
    the errored profiling record reaching T-100..T+900 do not set the window; the sums agree with dp_tokens."""
    from e2e_decompose import aiperf_window
    lines, recs, log, truth = prefix_share_hour(T)
    with tempfile.TemporaryDirectory() as d:
        export = Path(d) / "profile_export.jsonl"
        export.write_text("".join(json.dumps(r) + "\n" for r in recs))
        window = aiperf_window(str(export))
    assert window == truth["window"] == (T + 10, T + 70)
    events = batch_log.parse_lines(lines)
    theo = {"percent": 96.0, "fraction": 0.96, "lines": 3}
    res = batch_log.prefix_share(events, window, 2, theoretical=theo)
    h = res["headline"]
    assert (h["new_tokens"], h["cached_tokens"]) == (15000, 135000)
    assert abs(h["share"] - 0.9) < 1e-12 and h["computed_tok_s_gpu"] == 15000 / 60 / 2 == 125.0
    assert abs(h["theoretical_share"] - 0.96) < 1e-12 and abs(h["ratio"] - 0.9 / 0.96) < 1e-12
    assert res["window"]["seconds"] == 60.0
    assert res["lines"] == {"Prefill": 3, "Mix": 2, "per_rank": {"0": {"Prefill": 2, "Mix": 1}, "1": {"Prefill": 1, "Mix": 1}}}
    assert res["ranks"]["0"] == {"new_tokens": 9982, "cached_tokens": 108000, "share": 108000 / (9982 + 108000)}
    assert res["ranks"]["1"] == {"new_tokens": 5018, "cached_tokens": 27000, "share": 27000 / 32018}
    tok = batch_log.dp_tokens(events, [("w", *window)])["w"]
    assert sum(v["new_token"] for v in tok.values()) == 15000 and sum(v["cached_token"] for v in tok.values()) == 135000
    # the line at exactly the window start (T+10) is kept above; a window starting just after it drops it, and one ending
    # exactly at a line (T+60) drops that line too ([start, end))
    inside = batch_log.prefix_share(events, (T + 10.0005, T + 60.0), 2)["headline"]
    assert inside["new_tokens"] == 15000 - 4000 - 4970 == 6030 and inside["cached_tokens"] == 135000 - 36000 - 63000
    assert res["prompt_only"] is None and res["slices"] == []


def test_prefix_share_prompt_only_removes_the_decode_rows_verify_tokens() -> None:
    """--verify-rows 6: the Mix lines at T+30 (running 3, new-seq 1: 2 decode rows) and T+45 (4, 1: 3 rows) lose 12 and
    18 tokens, so 14,970 prompt tokens and a share of 135,000 / 149,970 (the headline is unchanged); Prefill lines lose
    none."""
    lines, recs, log, truth = prefix_share_hour(T)
    res = batch_log.prefix_share(batch_log.parse_lines(lines), truth["window"], 2, verify_rows=6)
    po = res["prompt_only"]
    assert po["prompt_tokens"] == 14970 == 15000 - 12 - 18 and po["cached_tokens"] == 135000
    assert abs(po["share"] - 135000 / 149970) < 1e-12 and abs(po["computed_tok_s_gpu"] - 14970 / 60 / 2) < 1e-12
    assert res["headline"]["new_tokens"] == 15000 and abs(res["headline"]["share"] - 0.9) < 1e-12
    assert "verify_rows x (#running-req - #new-seq)" in po["rule"]


def test_prefix_share_slices_partition_the_window() -> None:
    """3 slices of 20 s: [T+10, T+30) the Prefill lines of T+10 and T+20, [T+30, T+50) the Mix lines (the one at T+30 starts
    its slice), [T+50, T+70) the Prefill line of T+60; they add up to the headline."""
    lines, recs, log, truth = prefix_share_hour(T)
    res = batch_log.prefix_share(batch_log.parse_lines(lines), truth["window"], 2, slices=3)
    s = res["slices"]
    assert [(x["new_tokens"], x["cached_tokens"], x["lines"]) for x in s] == [(7000, 63000, 2), (3030, 9000, 2), (4970, 63000, 1)]
    assert abs(s[0]["share"] - 0.9) < 1e-12 and abs(s[1]["share"] - 9000 / 12030) < 1e-12
    assert abs(s[2]["computed_tok_s_gpu"] - 4970 / 20 / 2) < 1e-12
    assert sum(x["new_tokens"] for x in s) == 15000 and sum(x["cached_tokens"] for x in s) == 135000


def test_prefix_share_request_level_sums_count_requests_finishing_in_the_window() -> None:
    """The two ts_request_finished lines in the window (T+40, T+65) give 150,000 prompt, 135,000 cached, 15,000 new tokens;
    the ones at T+5 and T+71 are outside; without such lines the request-level result is None."""
    lines, recs, log, truth = prefix_share_hour(T)
    res = batch_log.prefix_share(batch_log.parse_lines(lines), truth["window"], 2, requests=batch_log.request_lines(lines))
    assert res["requests"] == {"finished": 2, "prompt_tokens": 150000, "cached_tokens": 135000, "new_tokens": 15000,
                               "share": 0.9}
    lines, _, _, _ = prefix_share_hour(T, requests=False)
    res = batch_log.prefix_share(batch_log.parse_lines(lines), truth["window"], 2, requests=batch_log.request_lines(lines))
    assert res["requests"] is None
    assert "absent" in batch_log.render_prefix_share(res)


def test_prefix_share_theoretical_is_the_last_line_in_percent() -> None:
    """The theoretical share is the last theoretical_prefix_cache_hit=X% line of aiperf.log (a percent, ANSI stripped);
    none gives None and a ratio of None."""
    lines, recs, log, truth = prefix_share_hour(T)
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "aiperf.log"
        p.write_text(log)
        assert batch_log.aiperf_theoretical(str(p)) == {"percent": 96.0, "fraction": 0.96, "lines": 3}
        p.write_text("nothing here\n")
        assert batch_log.aiperf_theoretical(str(p)) is None
    res = batch_log.prefix_share(batch_log.parse_lines(lines), truth["window"], 2)
    assert res["headline"]["theoretical_share"] is None and res["headline"]["ratio"] is None


def run_prefix_share(*args, env=None):
    return subprocess.run([sys.executable, str(HERE / "batch_log.py"), "prefix-share", *map(str, args)],
                          capture_output=True, text=True, check=True, env=env)


def test_prefix_share_command_reads_both_aiperf_layouts() -> None:
    """The command prints the headline and --json the same numbers, for a run directory's aiperf_artifacts/ (logs/aiperf.log)
    and a kept point's aiperf/ (aiperf.log)."""
    for layout in ("run", "point"):
        with tempfile.TemporaryDirectory() as name:
            log, art, truth = write_prefix_share_hour(name, T, layout)
            out = run_prefix_share(log, "--aiperf-dir", art, "--gpus", 2, "--verify-rows", 6, "--slices", 3, "--json")
            res = json.loads(out.stdout)
            h = res["headline"]
            assert (h["new_tokens"], h["cached_tokens"], h["computed_tok_s_gpu"]) == (15000, 135000, 125.0), layout
            assert abs(h["share"] - 0.9) < 1e-12 and abs(h["theoretical_percent"] - 96.0) < 1e-12
            assert abs(h["ratio"] - 0.9375) < 1e-12 and res["window"]["seconds"] == 60.0
            assert res["prompt_only"]["prompt_tokens"] == 14970 and res["requests"]["finished"] == 2 and len(res["slices"]) == 3
            assert res["notes"] == [] and out.stderr == ""
            text = run_prefix_share(log, "--aiperf-dir", art, "--gpus", 2).stdout
            assert "share reached cached/(new+cached) 90.000 %" in text and "theoretical share 96.000 %" in text
            assert "ratio share/theoretical 0.9375" in text and "computed prompt tok/s/GPU 125.0" in text
            assert "computed tokens (new) 15000, cached tokens 135000" in text and "not computed (give --verify-rows)" in text


VLLM_PREFIX_EXPORT = HERE / "fixtures" / "engine-logs" / "aiperf-server-metrics-vllm-dep8-prefix.json"
VLLM_PREFIX_LOG = HERE / "fixtures" / "engine-logs" / "aiperf-vllm-dep8-theoretical.log"


def vllm_aiperf_dir(d: str) -> str:
    """A kept vLLM point's aiperf/ layout over the fixtures (fixtures/engine-logs README): the cut export and aiperf.log."""
    (Path(d) / "server_metrics_export.json").symlink_to(VLLM_PREFIX_EXPORT)
    (Path(d) / "aiperf.log").symlink_to(VLLM_PREFIX_LOG)
    return d


def test_prefix_share_engine_vllm_reads_the_prometheus_counters() -> None:
    """prefix-share --engine vllm on the r9-c-vllm-c1024 hour's counters (fixtures/engine-logs, every engine's
    vllm:prompt_tokens_by_source and prefix_cache_hits/queries, equal to the full export's): computed 603,831,013 and
    cached 14,199,731,968 prompt tokens over 8 engines, share 95.921 %, the same as vLLM's own hits / queries, beside
    AIPerf's last theoretical 96.8 % (ratio 0.9909), over the export's 3,640.0 s profiling phase; the engine's own
    endpoint (32051, not the router 32050 the client targets) is read, as e2e_decompose.py --engine vllm reads it."""
    with tempfile.TemporaryDirectory() as d:
        art = vllm_aiperf_dir(d)
        res = json.loads(run_prefix_share("--engine", "vllm", "--aiperf-dir", art, "--gpus", 8, "--json").stdout)
        h = res["headline"]
        assert (h["new_tokens"], h["cached_tokens"]) == (603831013.0, 14199731968.0)
        assert abs(h["share"] - 14199731968 / 14803562981) < 1e-15 and round(100 * h["share"], 3) == 95.921
        assert (h["theoretical_percent"], h["theoretical_share"]) == (96.8, 0.968) and round(h["ratio"], 4) == 0.9909
        assert abs(res["window"]["seconds"] - 3640.002) < 1e-3 and round(h["computed_tok_s_gpu"], 1) == 20735.9
        assert res["engines"] == 8 and sorted(res["ranks"]) == [str(r) for r in range(8)]
        assert res["ranks"]["0"]["new_tokens"] == 75258142.0 and res["ranks"]["0"]["cached_tokens"] == 1772611968.0
        assert res["prometheus_hit"]["prefix_cache_queries"] == 14803562981.0
        assert res["prometheus_hit"]["share"] == h["share"] and res["notes"] == []
        assert res["aiperf"]["theoretical_lines"] == 2 and res["aiperf"]["endpoint"] == "http://127.0.0.1:32051/metrics"
        assert res["lines"] is None and res["prompt_only"] is None and res["slices"] == []
        text = run_prefix_share("--engine", "vllm", "--aiperf-dir", art, "--gpus", 8).stdout
        assert "computed tokens (new) 603831013, cached tokens 14199731968" in text
        assert "share reached cached/(new+cached) 95.921 %" in text and "theoretical share 96.800 %" in text
        assert "ratio share/theoretical 0.9909" in text and "computed prompt tok/s/GPU 20735.9" in text
        assert "prefix_cache_queries: hits 14199731968, queries 14803562981, share 95.921 %" in text
        # --server-metrics names the export in place of DIR/server_metrics_export.json
        (Path(d) / "server_metrics_export.json").unlink()
        again = json.loads(run_prefix_share("--engine", "vllm", "--aiperf-dir", art, "--gpus", 8, "--server-metrics",
                                            VLLM_PREFIX_EXPORT, "--json").stdout)
        assert again["headline"] == h


def test_prefix_share_engine_vllm_refusals() -> None:
    """--engine vllm takes no LOG, --verify-rows, --slices or --log-year (exit 2) and needs the export (exit 1, named);
    the TokenSpeed mode still needs a LOG and refuses the vLLM-only options (exit 2)."""
    def run(*args):
        return subprocess.run([sys.executable, str(HERE / "batch_log.py"), "prefix-share", *map(str, args)],
                              capture_output=True, text=True)
    with tempfile.TemporaryDirectory() as d:
        art = vllm_aiperf_dir(d)
        for extra in (["some.log"], ["--verify-rows", "6"], ["--slices", "2"], ["--log-year", "2026"]):
            done = run(*extra, "--engine", "vllm", "--aiperf-dir", art, "--gpus", 8)
            assert done.returncode == 2 and "--engine vllm reads the Prometheus counters" in done.stderr, extra
        (Path(d) / "server_metrics_export.json").unlink()
        done = run("--engine", "vllm", "--aiperf-dir", art, "--gpus", 8)
        assert done.returncode == 1 and "no AIPerf server metrics export" in done.stderr
        done = run("--aiperf-dir", art, "--gpus", 8)
        assert done.returncode == 2 and "the following arguments are required: log" in done.stderr
        done = run("x.log", "--aiperf-dir", art, "--gpus", 8, "--server-metrics", VLLM_PREFIX_EXPORT)
        assert done.returncode == 2 and "read with --engine vllm only" in done.stderr


def test_prefix_share_span_note_allows_a_short_tail_and_head() -> None:
    """The last batch line a second or two before the window's end (the last request's end) still spans it; lines that
    stop a minute short, start a minute late or are absent do not."""
    w = (1000.0, 5000.0)
    assert batch_log.logs_span_window([1000.0, 4998.3], w)
    assert batch_log.logs_span_window([1001.0, 4999.8], w)
    assert not batch_log.logs_span_window([1000.0, 4940.0], w)
    assert not batch_log.logs_span_window([1060.0, 5000.0], w)
    assert not batch_log.logs_span_window([], w)


def test_prefix_share_command_reads_the_logs_in_the_servers_time_zone() -> None:
    """A log of naive local timestamps (no Z) is read in the server_time_zone of the run.json beside it, whatever the
    process's TZ, as the other modes do (apply_record_time_zone): the same window, so the same sums; a log read in the wrong
    zone spans no part of the window and the command says so."""
    import re
    import zoneinfo
    with tempfile.TemporaryDirectory() as name:
        log, art, truth = write_prefix_share_hour(name, T, "point")
        ny = zoneinfo.ZoneInfo("America/New_York")
        text = log.read_text()
        for t in sorted(set(re.findall(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d+Z", text))):
            epoch = datetime.datetime.strptime(t, "%Y-%m-%dT%H:%M:%S.%fZ").replace(tzinfo=datetime.timezone.utc).timestamp()
            text = text.replace(t, datetime.datetime.fromtimestamp(epoch, ny).strftime("%Y-%m-%dT%H:%M:%S.%f"))
        log.write_text(text)
        env = {"TZ": "UTC", "PATH": "/usr/bin:/bin"}
        wrong = run_prefix_share(log, "--aiperf-dir", art, "--gpus", 2, "--json", env=env)
        assert any("do not span the whole window" in n for n in json.loads(wrong.stdout)["notes"])
        (log.parent / "run.json").write_text(json.dumps({"server_time_zone": {"name": "America/New_York", "utc_offset": "-05:00"}}))
        right = json.loads(run_prefix_share(log, "--aiperf-dir", art, "--gpus", 2, "--json", env=env).stdout)
    assert (right["headline"]["new_tokens"], right["headline"]["cached_tokens"]) == (15000, 135000) and right["notes"] == []


def test_prefix_misses_classes_pin_and_sum_to_the_recomputed_tokens() -> None:
    """The fixture hour's 9 counted requests fall in first (5), near_zero (1), partial_tail_lost (1) and partial_complete (2); every
    table (classes, agent depth, turn bucket, hit bucket) sums to the window's recomputed tokens (prompt - cached, 174,400),
    reprefill + delta = recomputed per class, the warm-up request and the errored one are not counted and the unjoined ones are named."""
    with tempfile.TemporaryDirectory() as name:
        log, art, truth = write_prefix_misses_hour(name, T)
        res = json.loads(subprocess.run([sys.executable, str(HERE / "batch_log.py"), "prefix-misses", str(log), "--aiperf-dir", str(art),
                                         "--slices", "2", "--json"], capture_output=True, text=True, check=True).stdout)
    t = res["tables"]
    assert (t["total"]["requests"], t["total"]["prompt_tokens"], t["total"]["cached_tokens"], t["total"]["recomputed_tokens"]) == \
        (9, 264000, 89600, 174400)
    c = t["classes"]
    assert {k: (c[k]["requests"], c[k]["recomputed_tokens"], c[k]["reprefill_tokens"]) for k in batch_log.MISS_CLASSES} == {
        "first": (5, 134400, 0), "near_zero": (1, 20744, 20244), "partial_tail_lost": (1, 18200, 17200),
        "partial_complete": (2, 1056, 56)}
    assert abs(c["near_zero"]["share_of_recomputed"] - 20744 / 174400) < 1e-12
    assert abs(t["total"]["hit_if_no_reprefill"] - (89600 + 37500) / 264000) < 1e-12
    assert c["later_turns"]["recomputed_tokens"] == 40000 and c["later_turns"]["requests"] == 4
    for tab in (t["classes"], *t["by_agent_depth"].values(), *t["by_turn_bucket"].values()):
        assert sum(tab[k]["recomputed_tokens"] for k in batch_log.MISS_CLASSES) == tab["all"]["recomputed_tokens"]
        assert all(v["reprefill_tokens"] + v["delta_tokens"] == v["recomputed_tokens"] for v in tab.values())
    for key in ("by_agent_depth", "by_turn_bucket"):
        assert sum(v["all"]["recomputed_tokens"] for v in t[key].values()) == 174400
    assert {k: v["all"]["requests"] for k, v in t["by_agent_depth"].items()} == {"0": 6, "1": 3}
    assert {k: v["all"]["requests"] for k, v in t["by_turn_bucket"].items()} == {"1-4": 6, "5-9": 3}
    assert {k: v["requests"] for k, v in t["hit_buckets"].items()} == {"<5%": 1, "5-50%": 1, "50-95%": 0, ">=95%": 2}
    assert sum(v["recomputed_tokens"] for v in t["hit_buckets"].values()) == 40000
    assert res["agreement"] == {"counted": 9, "aiperf_cache_read_differs": 0, "aiperf_isl_differs": 0}
    assert len(res["notes"]) == 1 and "2 AIPerf records have no server" in res["notes"][0]


def test_prefix_misses_low_hit_threshold_and_page_split() -> None:
    """--low-hit and the page (256 tokens) are the class boundaries: a 0.5 threshold makes the 41 % turn near_zero, a 20-token page
    makes the 32-token reprefill a lost tail."""
    with tempfile.TemporaryDirectory() as name:
        log, art, _ = write_prefix_misses_hour(name, T)
        recs = batch_log.aiperf_request_records(art / "profile_export.jsonl")
        requests = batch_log.request_lines(log.read_text().splitlines(True))
    rows, _ = batch_log.miss_requests(recs, requests, 256, low_hit=0.5)
    cls = {r["x_request_id"][:8]: r["class"] for r in rows if r["counted"]}
    assert cls["00000004"] == "near_zero" and cls["00000002"] == "near_zero"  # the 41 % turn is below a 0.5 threshold
    rows, _ = batch_log.miss_requests(recs, requests, page=20)
    assert {r["x_request_id"][:8]: r["class"] for r in rows if r["counted"]}["00000001"] == "partial_tail_lost"  # reprefill 32 > 20


def test_prefix_misses_hit_buckets_follow_low_hit() -> None:
    """The lowest hit bucket ends at --low-hit (the near_zero threshold; default 5 %, the names unchanged), the others at 50 % and
    95 % where those lie above it; the four later turns (hit 0 %, 41 %, and two at or above 95 %) fall by those edges."""
    names = batch_log.miss_hit_bucket_names
    assert names() == ["<5%", "5-50%", "50-95%", ">=95%"] and names(0.05) == names()
    assert names(0.1) == ["<10%", "10-50%", "50-95%", ">=95%"]
    assert names(0.5) == ["<50%", "50-95%", ">=95%"] and names(0.6) == ["<60%", "60-95%", ">=95%"]
    assert names(0.99) == ["<99%", ">=99%"]
    with tempfile.TemporaryDirectory() as name:
        log, art, _ = write_prefix_misses_hour(name, T)
        cmd = [sys.executable, str(HERE / "batch_log.py"), "prefix-misses", str(log), "--aiperf-dir", str(art)]
        default = json.loads(subprocess.run([*cmd, "--json"], capture_output=True, text=True, check=True).stdout)
        half = json.loads(subprocess.run([*cmd, "--json", "--low-hit", "0.5"], capture_output=True, text=True, check=True).stdout)
        text = subprocess.run([*cmd, "--low-hit", "0.5"], capture_output=True, text=True, check=True).stdout
    assert {k: v["requests"] for k, v in default["tables"]["hit_buckets"].items()} == {"<5%": 1, "5-50%": 1, "50-95%": 0, ">=95%": 2}
    assert {k: v["requests"] for k, v in half["tables"]["hit_buckets"].items()} == {"<50%": 2, "50-95%": 0, ">=95%": 2}
    assert half["tables"]["classes"]["near_zero"]["requests"] == 2  # the same threshold names the class
    assert "  <50%     requests      2 recomputed" in text and "<5%" not in text.split("LATER TURNS BY HIT")[1].split("RANK JOIN")[0]
    assert sum(v["recomputed_tokens"] for v in half["tables"]["hit_buckets"].values()) == 40000


def test_prefix_misses_text_names_the_release_groups_from_the_data() -> None:
    """The slice lines name the parent-release groups of the server metrics: the fixture's group 1 alone is "g1", never a
    made-up "g1/g2" with a zero group 2; groups 1 and 2 (or 3, or a host tier) are named as they come."""
    with tempfile.TemporaryDirectory() as name:
        log, art, _ = write_prefix_misses_hour(name, T)
        res = json.loads(subprocess.run([sys.executable, str(HERE / "batch_log.py"), "prefix-misses", str(log), "--aiperf-dir", str(art),
                                         "--slices", "2", "--json"], capture_output=True, text=True, check=True).stdout)

    def releases(groups):
        out = copy.deepcopy(res)
        for i, sl in enumerate(out["pool"]["slices"]):
            sl["parent_releases"] = {r: {k: v + i for k, v in g.items()} for r, g in groups.items()}
        return [x for x in batch_log.render_prefix_misses(out).splitlines() if x.startswith("slice ")]
    assert batch_log.miss_group_label("tier=device/group=2") == "g2" and batch_log.miss_group_label("tier=host/group=1") == "host:g1"
    assert batch_log.miss_group_label("other") == "other"
    one = releases({"0": {"tier=device/group=1": 7.0}, "1": {"tier=device/group=1": 0.0}})
    assert all(" r0 releases g1 " in x and " r1 releases g1 " in x and "g2" not in x for x in one), one
    assert one[0].endswith("r0 releases g1 7 r1 releases g1 0") and one[1].endswith("r0 releases g1 8 r1 releases g1 1"), one
    two = releases({"0": {"tier=device/group=1": 7.0, "tier=device/group=2": 3.0}, "1": {"tier=device/group=2": 4.0}})
    assert two[0].endswith("r0 releases g1/g2 7/3 r1 releases g1/g2 0/4"), two
    three = releases({"0": {"tier=device/group=3": 5.0}})
    assert three[0].endswith("r0 releases g3 5") and "g1" not in three[0], three
    many = releases({"0": {"tier=device/group=10": 1.0, "tier=device/group=2": 2.0}})
    assert many[0].endswith("r0 releases g2/g10 2/1"), many
    assert releases({"0": {}})[0].endswith("0 "), "no release series: no releases text"


def test_prefix_misses_reads_the_page_from_the_log_or_needs_it_given() -> None:
    """The page is the P of the log's Cache profile lines: a log without them is refused until --page gives it, and --page 256 (the
    fixture's P) gives the output the log's own P does."""
    with tempfile.TemporaryDirectory() as name:
        log, art, _ = write_prefix_misses_hour(name, T)
        cmd = [sys.executable, str(HERE / "batch_log.py"), "prefix-misses", str(log), "--aiperf-dir", str(art), "--json"]
        from_log = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
        log.write_text("".join(x for x in log.read_text().splitlines(True) if "Cache profile" not in x))
        refused = subprocess.run(cmd, capture_output=True, text=True)
        given = subprocess.run([*cmd, "--page", "256"], capture_output=True, text=True, check=True).stdout
    assert refused.returncode != 0 and "Cache profile lines are absent: give --page N" in refused.stderr
    assert json.loads(given)["tables"] == json.loads(from_log)["tables"]


def test_prefix_misses_rank_join_statuses_and_consecutive_turn_changes() -> None:
    """A request's rank is its first Prefill line with #cached-token = cached - 128 in [accepted, first token]: S1's two later turns
    (rank 0 then 1) and S2's three (1, 0, 0) are resolved exclusively, S5 and S6 (one key, lines on both ranks, overlapping
    windows) are ambiguous, S3 (no cached tokens) cold; the pairs count 2 changes in 3, by class near_zero 1/1, partial_tail_lost
    1/1, partial_complete 0/1 (the validation: a complete hit stays on its rank)."""
    with tempfile.TemporaryDirectory() as name:
        log, art, truth = write_prefix_misses_hour(name, T)
        res = json.loads(subprocess.run([sys.executable, str(HERE / "batch_log.py"), "prefix-misses", str(log), "--aiperf-dir", str(art),
                                         "--json"], capture_output=True, text=True, check=True).stdout)
    rk = res["ranks"]
    assert rk["status"] == {"resolved_exclusive": 6, "ambiguous": 2, "cold": 1} and rk["later_turns"] == 4
    assert {k: (v["changed"], v["pairs"]) for k, v in rk["pairs_exclusive"].items()} == {
        "all": (2, 3), "near_zero": (1, 1), "partial_tail_lost": (1, 1), "partial_complete": (0, 1)}
    assert (rk["validation"]["exclusive"]["changed"], rk["validation"]["exclusive"]["pairs"]) == (0, 1)
    assert {d: (v["changed"], v["pairs"]) for d, v in rk["pairs_exclusive_by_agent_depth"].items()} == {"0": (1, 1), "1": (1, 2)}
    assert rk["pairs_exclusive"]["all"]["sessions_with_change"] == 2
    assert rk["inferred_rank_change"]["moved_fraction"] == 0.5


def test_prefix_misses_pool_timeline_and_pool_state_split() -> None:
    """Rank 0's resident pool reaches 100 % at T+205 (offset 95 s from the window start), rank 1's at T+300 (190 s); 215 / 120 of
    the 310 profiled seconds are full; the Decode lines' pages give rank 0 99.5 % at T+300; the 9 counted requests split 3 not
    full / 6 full by whether any rank was full in the second they started; the two slices of 155 s carry the class tokens."""
    with tempfile.TemporaryDirectory() as name:
        log, art, truth = write_prefix_misses_hour(name, T)
        res = json.loads(subprocess.run([sys.executable, str(HERE / "batch_log.py"), "prefix-misses", str(log), "--aiperf-dir", str(art),
                                         "--slices", "2", "--json"], capture_output=True, text=True, check=True).stdout)
    p = res["pool"]
    assert p["cache_profile"] == [{"parent_bytes": 3225600, "page_tokens": 256, "pool_pages": 1000, "token_capacity": 256000}] * 2
    m = p["metrics"]["ranks"]
    assert (m["0"]["first_full_offset_s"], m["0"]["seconds_full"], m["0"]["seconds_profiled"]) == (95.0, 215, 310)
    assert (m["1"]["first_full_offset_s"], m["1"]["seconds_full"]) == (190.0, 120)
    assert abs(m["0"]["resident_max"] - 1.0) < 1e-12 and m["1"]["active_tokens_mean"] == 2000
    assert m["0"]["resident_tokens_mean"] is None and m["0"]["cached_only_tokens_mean"] is None  # the fixture has no such gauge
    assert p["metrics"]["totals"]["cache_releases"] == {"0": {"tier=device/group=1/unit=parents": 7.0}, "1": {"tier=device/group=1/unit=parents": 9.0}}
    assert m["0"]["parent_releases"]["tier=device/group=1"] == {"parents_in_window": 7.0, "first_release_offset_s": 100.0}
    assert m["1"]["parent_releases"]["tier=device/group=1"] == {"parents_in_window": 9.0, "first_release_offset_s": 195.0}
    d0 = p["decode_pages"]["0"]
    assert (d0["lines_total"], d0["pool_pages"], d0["first_full_offset_s"]) == (2, 1000, 190.0) and abs(d0["resident_max"] - 0.995) < 1e-12
    assert p["decode_pages"]["1"]["first_full_utc"] is None
    ps = p["by_pool_state"]
    assert {k: v["all"]["requests"] if "all" in v else sum(v[c]["requests"] for c in batch_log.MISS_CLASSES) for k, v in ps.items()} == \
        {"not_full": 3, "full": 6}
    assert ps["full"]["near_zero"]["requests"] == 1 and ps["not_full"]["near_zero"]["requests"] == 0
    s0, s1 = p["slices"]
    assert (s0["requests"], s1["requests"]) == (7, 2) and s0["requests"] + s1["requests"] == 9
    assert s0["recomputed_tokens"] + s1["recomputed_tokens"] == 174400
    assert s0["near_zero_tokens"] == 20744 and s1["first_tokens"] == 10000 and s0["ranks"]["0"]["full_fraction"] > 0.38
    assert s0["parent_releases"] == {"0": {"tier=device/group=1": 7.0}, "1": {"tier=device/group=1": 0.0}}
    assert s1["parent_releases"] == {"0": {"tier=device/group=1": 0.0}, "1": {"tier=device/group=1": 9.0}}
    assert s1["ranks"]["0"]["full_fraction"] == 1.0 and s1["ranks"]["1"]["full_fraction"] > 0.77


def test_prefix_misses_text_and_missing_metrics_export() -> None:
    """The text form names the classes and the rank join; without server_metrics_export.json the pool comes from the log alone."""
    with tempfile.TemporaryDirectory() as name:
        log, art, truth = write_prefix_misses_hour(name, T)
        text = subprocess.run([sys.executable, str(HERE / "batch_log.py"), "prefix-misses", str(log), "--aiperf-dir", str(art)],
                              capture_output=True, text=True, check=True).stdout
        (art / "server_metrics_export.json").unlink()
        res = json.loads(subprocess.run([sys.executable, str(HERE / "batch_log.py"), "prefix-misses", str(log), "--aiperf-dir", str(art),
                                         "--json"], capture_output=True, text=True, check=True).stdout)
    import re
    assert re.search(r"partial_tail_lost\s+1\s+18200\s+10\.4", text) and "consecutive turns, both exclusive: all 2/3" in text
    assert "counted requests 9 (prompt 264000, cached 89600, recomputed 174400" in text
    assert res["pool"]["metrics"] is None and res["pool"]["by_pool_state"] is None and res["pool"]["decode_pages"]["0"]["lines_total"] == 2


def gateway_workers(*args):
    return subprocess.run([sys.executable, str(HERE / "batch_log.py"), "gateway-workers", *map(str, args)],
                          capture_output=True, text=True, check=True).stdout


def test_gateway_workers_interpolates_the_window_between_snapshots() -> None:
    """Window 00:00 .. 01:00 on counters 0 -> 100 (00:30) -> 300 (01:30): rank 0 is 50 at 00:00 and 200 at 01:00, rank 1 is 20 and 60."""
    with tempfile.TemporaryDirectory() as name:
        d = write_gateway_snapshots(Path(name) / "gateway")
        text = gateway_workers(d, "--window", "2026-01-01T00:00:00Z,2026-01-01T01:00:00Z")
    lines = text.splitlines()
    assert lines[0] == ("snapshot UTC | rank0 requests_total (active) | rank1 requests_total (active) | excluded | "
                        "workers_overloaded | selection_total by policy | overload fallbacks, sheds")
    assert lines[1] == "23:30:00 | 0.0 (0.0) | 0.0 (0.0) | {'0': 'pending'} | 0.0 | {'passthrough': 0.0} | 0, 0"
    assert lines[2] == "00:30:00 | 100.0 (90.0) | 40.0 (10.0) | {'0': 'overloaded'} | 1.0 | {'passthrough': 140.0} | 0, 0"
    assert lines[3] == "01:30:00 | 300.0 (200.0) | 80.0 (20.0) | {'0': 'overloaded'} | 1.0 | {'passthrough': 380.0} | 0, 0"
    assert lines[4] == ("profile window requests per rank, interpolated between the bracketing snapshots "
                        "(approximate; snapshots every 3600 s): {'0': 150.0, '1': 40.0}")
    assert lines[5] == "last snapshot (01:30:00 UTC) cumulative requests_total per rank: {'0': 300.0, '1': 80.0}"
    assert len(lines) == 6


def test_gateway_workers_json_out_and_json_are_the_same_bytes() -> None:
    """--json-out writes the file a caller keeps beside the text on stdout; --json prints the same bytes (indent 1, no trailing newline)."""
    with tempfile.TemporaryDirectory() as name:
        d = write_gateway_snapshots(Path(name) / "gateway")
        window = "2026-01-01T00:00:00Z,2026-01-01T01:00:00Z"
        text = gateway_workers(d, "--window", window, "--json-out", Path(name) / "gateway.json")
        written = (Path(name) / "gateway.json").read_text()
        printed = gateway_workers(d, "--window", window, "--json")
    assert printed == written and not written.endswith("\n") and "profile window requests" in text
    res = json.loads(written)
    assert res["window_requests_interpolated"] == {"0": 150.0, "1": 40.0} and res["ranks"] == ["0", "1"]
    assert res["window"] == {"start": "2026-01-01T00:00:00Z", "end": "2026-01-01T01:00:00Z"}
    assert res["last_snapshot_totals"] == {"0": 300.0, "1": 80.0}
    assert [s["file"] for s in res["snapshots"]] == ["metrics-20251231T233000Z.txt", "metrics-20260101T003000Z.txt",
                                                      "metrics-20260101T013000Z.txt"]
    assert res["snapshots"][1] == {"t": 1767227400.0, "file": "metrics-20260101T003000Z.txt", "requests_total": {"0": 100.0, "1": 40.0},
                                   "requests_active": {"0": 90.0, "1": 10.0}, "excluded": {"0": "overloaded"}, "overloaded": 1.0,
                                   "selection": {"passthrough": 140.0}, "fallback": 0, "shed": 0}
    assert written == json.dumps(res, indent=1)


def test_gateway_workers_without_a_window_or_outside_the_snapshots() -> None:
    """No window: the table alone and no window keys; a window before the first snapshot: None per rank; one snapshot: spacing '?'."""
    with tempfile.TemporaryDirectory() as name:
        d = write_gateway_snapshots(Path(name) / "gateway")
        plain = gateway_workers(d, "--json")
        before = gateway_workers(d, "--window", "2025-12-31T20:00:00Z,2026-01-01T00:00:00Z")
        one = Path(name) / "one"
        one.mkdir()
        fname, text = gateway_snapshot("20260101T003000Z", 100, 40, 90, 10, "overloaded", 1)
        (one / fname).write_text(text)
        single = gateway_workers(one, "--window", "2026-01-01T00:00:00Z,2026-01-01T01:00:00Z")
    assert "window_requests_interpolated" not in json.loads(plain)
    assert before.splitlines()[-2].endswith("{'0': None, '1': None}")
    assert "snapshots every ? s): {'0': None, '1': None}" in single


def test_gateway_workers_window_reads_times_as_every_mode_does() -> None:
    """The window is read by parse_time, the toolkit's one reader of window bounds: epoch seconds and an ISO time
    without an offset (UTC, whatever this process's time zone) give the same rows as the Z form."""
    with tempfile.TemporaryDirectory() as name:
        d = write_gateway_snapshots(Path(name) / "gateway")
        want = json.loads(gateway_workers(d, "--window", "2026-01-01T00:00:00Z,2026-01-01T01:00:00Z", "--json"))
        for window in ("1767225600,1767229200", "2026-01-01T00:00:00,2026-01-01T01:00:00"):
            env = {**os.environ, "TZ": "America/New_York"}
            got = json.loads(subprocess.run([sys.executable, str(HERE / "batch_log.py"), "gateway-workers", str(d), "--window",
                                             window, "--json"], capture_output=True, text=True, check=True, env=env).stdout)
            assert got["window_requests_interpolated"] == want["window_requests_interpolated"] == {"0": 150.0, "1": 40.0}, window


def test_gateway_workers_no_snapshot() -> None:
    """An empty or missing directory gives the header line and an empty result, with or without a window."""
    header = ("snapshot UTC |  | excluded | workers_overloaded | selection_total by policy | overload fallbacks, sheds\n")
    with tempfile.TemporaryDirectory() as name:
        for d in (name, Path(name) / "missing"):
            assert gateway_workers(d, "--window", "2026-01-01T00:00:00Z,2026-01-01T01:00:00Z") == header
            assert gateway_workers(d) == header
            assert gateway_workers(d, "--json") == json.dumps({"ranks": [], "snapshots": [], "window": {"start": "", "end": ""}}, indent=1)


def test_gateway_workers_reads_prometheus_samples_with_a_timestamp_or_no_labels() -> None:
    """engine_logs.parse_prom_text reads the sample lines: a trailing timestamp is not the value, a series without labels counts."""
    with tempfile.TemporaryDirectory() as name:
        fname, text = gateway_snapshot("20260101T003000Z", 100, 40, 90, 10, "overloaded", 1)
        text = text.replace('smg_workers_overloaded{model="m"} 1', "smg_workers_overloaded 3").replace(
            'smg_worker_requests_total{worker="ipc:///tmp/x/ts-serve-1@1",model="m"} 40',
            'smg_worker_requests_total{worker="ipc:///tmp/x/ts-serve-1@1",model="m"} 40 1767227400000')
        Path(name, fname).write_text(text)
        res = json.loads(gateway_workers(name, "--json"))
    assert res["snapshots"][0]["overloaded"] == 3.0 and res["snapshots"][0]["requests_total"] == {"0": 100.0, "1": 40.0}



START_MEMORY = HERE / "fixtures" / "start-memory"
START_075 = START_MEMORY / "r16-hour1-start-lines.log"   # dsv41-mi355-c64-384 r16-hour1-c1024 at 0.75 (cut)
START_083 = START_MEMORY / "r15-c-hour-start-lines.log"  # r15-c-hour at 0.83 (reconstructed from its quoted lines)


def predict(*args):
    done = subprocess.run([sys.executable, str(HERE / "batch_log.py"), "memory", *map(str, args), "--json"],
                          capture_output=True, text=True, check=True)
    return json.loads(done.stdout)


def test_memory_start_terms_of_the_kept_075_start() -> None:
    """start_memory_terms on r16-hour1's start lines: T0 the lowest of the eight Init comm buff end lines, u from the
    ServerArgs dump, the graph reserve and Cache resident terms every rank logged alike, each rank's Device free."""
    t = batch_log.start_memory_terms([str(START_075)])
    assert (t["t0_gib"], t["utilization"], t["graph_reserve_bytes"]) == (281.625, 0.75, 5425846620)
    assert (t["parent_bytes"], t["parents_logged"], t["arena_bytes"]) == (3225600, 41707, 134533324800)
    assert (t["fixed_workspace_bytes"], t["budget_bytes"]) == (15034105160, 149568366244)
    assert t["agree"] == {"graph_reserve": True, "cache_resident": True}
    assert t["lines"] == {"init_comm": 8, "graph_reserve": 8, "cache_resident": 8, "summaries": 8}
    assert (min(t["free_gib"].values()), max(t["free_gib"].values()), t["device_total_gib"]) == (77.43, 78.30, 287.98)


def test_memory_predict_utilization_reproduces_the_kept_starts() -> None:
    """--predict-utilization from one kept start reproduces it and the other: from the 0.75 start (r16-hour1) 41,708
    parents (41,707 usable, as its Cache resident line logs) and 77.43-78.30 GiB free at 0.75, and at 0.83 r15-c-hour's
    logged 49,207 usable parents with 54.90-55.77 GiB free (logged 54.90-55.78: the summary's 0.01 rounding); from the
    0.83 start, its own 49,208 and 54.90-55.78 exactly, and with the 0.75 start's graph reserve and workspace its
    41,708 parents and 77.43-78.31 (logged 77.43-78.30)."""
    r = {row["utilization"]: row for row in predict(START_075, "--predict-utilization", "0.83,0.75")["rows"]}
    assert (r[0.75]["parents"], r[0.75]["usable_parents"]) == (41708, 41707)
    assert [round(x, 2) for x in r[0.75]["free_after_start_gib"]] == [77.43, 78.30]
    assert (r[0.83]["parents"], r[0.83]["usable_parents"]) == (49208, 49207)
    assert [round(x, 2) for x in r[0.83]["free_after_start_gib"]] == [54.90, 55.77]
    assert round(r[0.83]["kv_gib"], 2) == 147.82 and round(r[0.75]["kv_gib"], 2) == 125.29
    own = predict(START_083, "--predict-utilization", "0.83")
    assert own["rows"][0]["usable_parents"] == own["terms"]["parents_logged"] == 49207
    assert own["rows"][0]["parents"] * 3225600 == own["terms"]["arena_bytes"]
    assert [round(x, 2) for x in own["rows"][0]["free_after_start_gib"]] == [54.90, 55.78]
    other = predict(START_083, "--predict-utilization", "0.75", "--graph-bytes", 5425846620,
                    "--workspace-bytes", 15034105160)["rows"][0]
    assert (other["parents"], other["usable_parents"]) == (41708, 41707)
    assert [round(x, 2) for x in other["free_after_start_gib"]] == [77.43, 78.31]


def test_memory_predict_utilization_gives_the_audits_ladder() -> None:
    """With F from the 0.83 start, free after start from the 0.75 start (--free-from), the baseline build's estimated
    graph reserve and workspace and the 18.5-23.3 GiB serving draw, the ladder is the r1-args-audit's section 6 table
    (kv_ladder.py) row for row."""
    res = predict(START_083, "--free-from", START_075, "--predict-utilization", "0.92,0.9,0.88,0.85,0.83,0.8,0.75",
                  "--graph-bytes", 7847552965, "--workspace-bytes", 17316258120, "--draw", "18.5,23.3")
    assert round(res["F_gib"], 3) == 214.756
    got = [(r["utilization"], r["parents"], round(r["kv_gib"], 2), *[round(x, 2) for x in r["free_after_start_gib"]],
            *[round(x, 2) for x in r["device_used_after_start_gib"]], *[round(x, 2) for x in r["hour_minimum_free_gib"]])
           for r in res["rows"]]
    assert got == [(0.92, 56187, 168.79, 29.55, 30.42, 257.56, 258.43, 6.25, 11.92),
                   (0.9, 54312, 163.16, 35.19, 36.06, 251.92, 252.79, 11.89, 17.56),
                   (0.88, 52437, 157.52, 40.82, 41.69, 246.29, 247.16, 17.52, 23.19),
                   (0.85, 49624, 149.07, 49.27, 50.14, 237.84, 238.71, 25.97, 31.64),
                   (0.83, 47749, 143.44, 54.9, 55.77, 232.21, 233.08, 31.6, 37.27),
                   (0.8, 44937, 134.99, 63.35, 64.22, 223.76, 224.63, 40.05, 45.72),
                   (0.75, 40250, 120.91, 77.43, 78.3, 209.68, 210.55, 54.13, 59.8)]
    text = subprocess.run([sys.executable, str(HERE / "batch_log.py"), "memory", str(START_083), "--free-from",
                           str(START_075), "--predict-utilization", "0.9", "--graph-bytes", "7847552965",
                           "--workspace-bytes", "17316258120", "--draw", "18.5,23.3"], capture_output=True, text=True,
                          check=True).stdout
    assert "| 0.90 | 54312 (54311) | 163.16 | 35.19-36.06 | 251.92-252.79 | 11.89-17.56 |" in text


def test_memory_predict_utilization_takes_added_weight_bytes() -> None:
    """--weight-bytes W: the predicted start's KV pool loses W bytes (its parents at the same utilization drop by
    W / parent_bytes for whole parents), free after start stays; 0 is the start itself."""
    base = predict(START_075, "--predict-utilization", "0.75")["rows"][0]
    same = predict(START_075, "--predict-utilization", "0.75", "--weight-bytes", 0)["rows"][0]
    assert same == base
    res = predict(START_075, "--predict-utilization", "0.75", "--weight-bytes", 3225600 * 101)
    assert res["weight_bytes"] == 3225600 * 101
    assert res["rows"][0]["parents"] == base["parents"] - 101
    assert res["rows"][0]["free_after_start_gib"] == base["free_after_start_gib"]
    text = subprocess.run([sys.executable, str(HERE / "batch_log.py"), "memory", str(START_075),
                           "--predict-utilization", "0.75", "--weight-bytes", "322560000"], capture_output=True,
                          text=True, check=True).stdout
    assert ", weights +322560000 B;" in text and f"| 0.75 | {base['parents'] - 100} " in text
    done = subprocess.run([sys.executable, str(HERE / "batch_log.py"), "memory", str(START_075), "--weight-bytes",
                           "1"], capture_output=True, text=True)
    assert done.returncode == 2 and "--weight-bytes go with --predict-utilization" in done.stderr


def test_memory_predict_utilization_refusals() -> None:
    """Bad fractions or draw, the record options with --predict-utilization and its options without it exit 2; a log
    without the start lines exits 1 naming what it lacks."""
    def run(*args):
        return subprocess.run([sys.executable, str(HERE / "batch_log.py"), "memory", *map(str, args)],
                              capture_output=True, text=True)
    for args in (["--predict-utilization", "0.9,1.2"], ["--predict-utilization", "x"], ["--predict-utilization", "0.9",
                 "--draw", "5"], ["--predict-utilization", "0.9", "--draw", "9,3"], ["--predict-utilization", "0.9",
                 "--table"], ["--graph-bytes", "1"], ["--draw", "1,2"]):
        done = run(START_075, *args)
        assert done.returncode == 2, args
    with tempfile.TemporaryDirectory() as d:
        empty = Path(d) / "server.stderr.log"
        empty.write_text("nothing\n")
        done = run(empty, "--predict-utilization", "0.9")
        assert done.returncode == 1 and "lacks t0_gib, utilization, graph_reserve_bytes" in done.stderr



def test_ttft_openings_needs_no_rank_and_separates_the_cap_floor() -> None:
    row = dict(start=0.5, accepted=1.0, ttft_s=5.0, phase="profiling", error=False, new=9)
    rows = [row, dict(row, new=1), dict(row, phase="warmup"), dict(row, error=True)]
    out = batch_log.ttft_openings(rows, [2, 3, 5], (0, 4), request_cap=8)
    t = out["total"]
    assert t["n"] == 2 and t["pre_s"] == 1 and t["to_open_s"] == 2
    assert t["span_s"] == 6 and t["intervals"] == 4 and t["terminal_s"] == 1
    assert t["cap_span_s"] == 1 and t["short_span_s"] == 3 and t["short_passed"] == 1
    assert t["inconsistent"] == 0 and t["outside"] == 0
    assert batch_log.ttft_openings([row], [6], (0, 4))["total"]["unbracketed"] == 1


def test_opening_capacity_local_room_and_full_rank() -> None:
    def line(tokens, q, rows=1):
        return dict(kind="Mix", running=rows, new_seq=1, new_token=tokens, queue=q)
    lines = {0: line(8, 2), 1: line(7, 1), 2: line(6, 0), 3: line(7, 2, 3)}
    rounds = [dict(ts=1, lines=lines), dict(ts=3, lines=lines)]
    out = batch_log.opening_capacity(rounds, (0, 2), 8, 1, 3)
    t = out["total"]
    assert t["tokens"] == 26 and t["queue_s"] == 10 and t["full_queue_s"] == 4
    assert t["local"] == 1 and t["local_s"] == 2 and t["queued_s"] == 6
    assert t["spare"] == 4 and t["spare_queued"] == 2
    assert out["ranks"][1]["local_s"] == 2 and out["bins"][0] == t
    try:
        batch_log.opening_capacity(rounds[:1], (0, 2), 8, 1, 3)
    except ValueError as exc:
        assert "next prompt" in str(exc)
    else:
        assert False


def test_prompt_population_bounds_unscored_requests() -> None:
    requests = [dict(rid=k, kind=kind, ts=t) for k in ("a", "b") for kind, t in (("accepted", 1), ("finished", 5))]
    rows = [dict(rid="a", counted=True)]
    assert batch_log.prompt_population(requests, rows, (0, 3)) == {
        "accepted": 2, "joined": 1, "extra": 1, "extra_lifetime_s": 4}
    try:
        batch_log.prompt_population(requests[:-1], rows, (0, 3))
    except ValueError as exc:
        assert "finish" in str(exc)
    else:
        assert False


def test_prompt_response_keeps_cadence_and_reprices_the_cycle() -> None:
    itl, books = _rank_inputs()
    z = batch_log.prompt_response(itl, books, 0, 0, 3, 32768, True, 4)
    assert abs(z["ttft_change_s"]) < 1e-7 and abs(z["total"] - 480000) < 1e-5
    x = batch_log.prompt_response(itl, books, 0, -20, 0, 32768)
    assert abs(x["ttft_change_s"] + 0.020) < 1e-7 and x["N"] == 16
    y = batch_log.prompt_response(itl, books, 0, -20, 3, 32768, True, 4)
    assert y["N"] == 16 and y["work_ratio"] < 1
    assert abs(y["ttft_change_s"] - y["terminal_change_s"] - 3 * (y["spacing_ratio"] - 1)
               - 4 * (y["work_ratio"] - 1)) < 1e-7


def _ttft_parts(name, spans=True):
    """ttft-parts --json over write_ttft_parts_hour (with or without its span file), and its --rows-out rows by (session, turn)."""
    import csv
    log, art, span_file = write_ttft_parts_hour(name, T)
    cmd = [sys.executable, str(HERE / "batch_log.py"), "ttft-parts", str(log), "--aiperf-dir", str(art), "--page", "256",
           "--budget", "8192", "--json", "--rows-out", str(Path(name) / "rows.csv")] + (["--spans", str(span_file)] if spans else [])
    out = json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout)
    with open(Path(name) / "rows.csv") as fh:
        rows = {(r["cid"], r["turn_index"]): r for r in csv.DictReader(fh)}
    return out, rows


def test_ttft_parts_splits_each_request_at_the_gate_openings_with_spans() -> None:
    """S1's second turn is accepted at +11.5: the next prefill round opens at +12 (to_open 0.5 s), its rank extends S3 there
    (passed 1), its first chunk is at +14 (behind 2.0 s), its first token at +15 (prefill 1.0 s, 1 chunk); pre 10 ms, post 2 ms
    sum to AIPerf's TTFT 3.512 s. Every request's rank comes from its round's only partition of #cached-token, S1's cold first
    turn from its session; S2's prompt took 2 rounds; the tail (TTFT >= p90) is S1's second turn alone."""
    with tempfile.TemporaryDirectory() as name:
        res, rows = _ttft_parts(name)
    r = rows[("S1", "1")]
    got = {k: round(float(r[k]), 3) for k in ("pre", "to_open", "behind", "prefill", "post", "ttft", "queue")}
    assert got == {"pre": 0.01, "to_open": 0.5, "behind": 2.0, "prefill": 1.0, "post": 0.002, "ttft": 3.512, "queue": 2.51}
    assert (r["passed"], r["chunks"], r["rank"], r["rank_source"], r["rank_queue"], r["new"]) == ("1", "1", "0", "round", "3", "4000")
    assert {k: (v["rank"], v["rank_source"]) for k, v in rows.items()} == {
        ("S1", "0"): ("0", "session"), ("S2", "0"): ("1", "round"), ("S3", "0"): ("0", "round"), ("S1", "1"): ("0", "round"),
        ("S4", "0"): ("1", "round")}
    assert rows[("S2", "0")]["chunks"] == "2" and rows[("S1", "0")]["chunks"] == "1"
    assert (float(rows[("S2", "0")]["chunk_span"]), float(rows[("S2", "0")]["last_to_token"])) == (2.0, 1.0)
    assert (float(r["chunk_span"]), float(r["last_to_token"])) == (0.0, 1.0)
    assert res["tail"]["n"] == 1 and res["tail"]["composition"]["rank"]["0"] == {
        "all": 3, "tail": 1, "tail_rate": 1 / 3, "share_of_all": 0.6, "share_of_tail": 1.0}
    assert res["parts"]["behind"]["tail"]["p50"] == 2.0 and res["parts"]["to_open"]["tail"]["p50"] == 0.5
    assert res["rank_join"]["ranked"] == {"round": 4, "session": 1}
    assert res["gate"]["openings"] == 3 and res["gate"]["budget_tokens"] == 8192
    assert res["ranks"]["0"]["requests"] == 3 and res["ranks"]["1"]["new_tokens"] == 8000


def test_ttft_parts_utilization_by_rank_and_bin() -> None:
    """Each rank's utilization is its computed prompt tokens over the openings x budget: three openings of 8192 tokens; rank 0
    computed 4000 + 2000 + 1000, rank 1 8192 + 3000 + 500 (its T+10 line the only full-budget one); the one bin holds every
    opening, so its per-rank utilization equals the window's."""
    with tempfile.TemporaryDirectory() as name:
        res, _ = _ttft_parts(name)
    assert res["ranks"]["0"]["utilization"] == 7000 / (3 * 8192)
    assert res["ranks"]["1"]["utilization"] == 11692 / (3 * 8192)
    b = res["bins"]["0"]["by_rank"]
    assert {k: (v["computed_prompt_tokens"], v["prefill_lines"], v["full_budget_lines"]) for k, v in b.items()} == {
        "0": (7000, 3, 0), "1": (11692, 3, 1)}
    assert b["1"]["utilization"] == res["ranks"]["1"]["utilization"]
    from batch_log import render_ttft_parts
    text = render_ttft_parts(res)
    assert "per bin and rank" in text and "| 0 | 3 | 0.285 (0/3) " in text and " 0.476 (1/3) " in text


def test_ttft_parts_without_spans_estimates_first_chunks_from_the_first_token() -> None:
    """Without spans a request's first chunk is the last prefill round before its first token, less ceil(new / cap) - 1
    rounds, kept where that round's partition is unique: S1's second turn and S4 (round +14) get the same parts as with spans
    (prefill now runs to AIPerf's first token, post 0); S2's prompt took two rounds though it is under the cap, so its estimate
    (+12, with S3) breaks that round's #cached-token sum: both stay unranked rather than misplaced; S1's cold first turn has
    its session's rank and no first chunk."""
    with tempfile.TemporaryDirectory() as name:
        res, rows = _ttft_parts(name, spans=False)
    r = rows[("S1", "1")]
    assert {k: round(float(r[k]), 3) for k in ("to_open", "behind", "prefill", "post")} == {
        "to_open": 0.5, "behind": 2.0, "prefill": 1.002, "post": 0.0}
    assert {k: (v["rank"], v["rank_source"]) for k, v in rows.items()} == {
        ("S1", "0"): ("0", "session"), ("S2", "0"): ("", ""), ("S3", "0"): ("", ""), ("S1", "1"): ("0", "round"),
        ("S4", "0"): ("1", "round")}
    assert rows[("S1", "0")]["queue"] == "" and res["spans"] is False and res["parts"]["queue"]["all"]["n"] == 2
    assert res["rank_join"]["passes"][0]["rounds"] == {"unique": 1, "total": 1}
    from batch_log import render_ttft_parts
    assert "first chunk known for 2 of 5 requests" in render_ttft_parts(res)


def test_ttft_parts_text_and_refusals() -> None:
    with tempfile.TemporaryDirectory() as name:
        log, art, spans = write_ttft_parts_hour(name, T)
        text = subprocess.run([sys.executable, str(HERE / "batch_log.py"), "ttft-parts", str(log), "--aiperf-dir", str(art),
                               "--page", "256", "--spans", str(spans)], capture_output=True, text=True, check=True).stdout
        bad = subprocess.run([sys.executable, str(HERE / "batch_log.py"), "ttft-parts", str(log), "--aiperf-dir", str(art),
                              "--tail-q", "1.5"], capture_output=True, text=True)
    assert "| behind | 5 |" in text and "tail by rank" in text and "per bin of the window" in text
    assert "first chunk known for" not in text
    assert bad.returncode != 0 and "--tail-q" in bad.stderr


def _itl_budget_fixture(tmp: Path):
    """Two lockstep ranks, 20 rounds: decode-only rounds of 0.1 s and Mix rounds at 4, 9 and 14 (rank 0 extends 8,000,
    4,000 and 12,000 #new-token with 10 decode rows; at round 9 rank 1 only decodes, a peer-held round) taking 1.0, 0.6
    and 1.4 s. Lines are written at dispatch and round i runs from the dispatch of round i+1 to that of i+2
    (ROUND_LAG). One AIPerf request decodes through rounds 0-15: its first chunk at the end of round 0, then one chunk
    at the end of each later round, 53 tokens (52 after the first chunk over 15 gaps)."""
    dur = {4: 1.0, 9: 0.6, 14: 1.4}
    tokens = {4: 8000, 9: 4000, 14: 12000}
    t = [T, T + 0.1]
    for i in range(1, 21):
        t.append(t[-1] + dur.get(i - 1, 0.1))
    lines = []
    for i in range(20):
        for rank in (0, 1):
            if i in dur and (rank == 0 or i != 9):
                lines.append(batch(t[i] + 0.0005 * rank, "Mix", rank, new_seq=1, new_token=tokens[i] + 60,
                                   running_req=11, queue_req=2))
            else:
                lines.append(batch(t[i] + 0.0005 * rank, "Decode", rank, running_req=10, queue_req=0, acc=3.5))
    log = tmp / "server.stderr.log"
    log.write_text("".join(lines))
    gaps = [1e3 * dur.get(i, 0.1) for i in range(1, 16)]
    first = t[2] + 0.005
    start = T - 0.5
    rec = {"metadata": {"benchmark_phase": "profiling", "request_start_ns": int(start * 1e9),
                        "request_end_ns": int((first + sum(gaps) / 1e3) * 1e9)},
           "metrics": {"time_to_first_token": {"value": (first - start) * 1e3}, "output_sequence_length": {"value": 53},
                       "inter_token_latency": {"value": sum(gaps) / 52}, "inter_chunk_latency": {"value": gaps}}}
    warm = dict(rec, metadata=dict(rec["metadata"], benchmark_phase="warmup"))
    export = tmp / "profile_export.jsonl"
    export.write_text(json.dumps(warm) + "\n" + json.dumps(rec) + "\n")
    return log, export, t


def test_itl_budget_timeline_tables_passes_per_rank_and_reconciles_the_pooled_token_time() -> None:
    """--timeline on the itl-budget fixture: 3 mix passes (1.0, 0.6, 1.4 s) every 5th pass and 15 decode-only passes
    of 0.1 s; rank 0's own-extend fit is exact (200 ms + 0.1 ms a prompt token, zero residual); rank 1 dispatches
    0.5 ms after rank 0 in every pass (last in all); every pass holds 20 decode rows, so the predicted pooled ms per
    token is the mean pass over the acceptance; the request's measured pooled time is its 4,200 ms of gaps over its
    52 tokens; its 15 chunks carry 52/15 tokens, 12 gaps in [100, 150) ms and 2 in [1000, 2000)."""
    with tempfile.TemporaryDirectory() as d:
        log, export, t = _itl_budget_fixture(Path(d))
        events = batch_log.parse_lines(open(log).read().splitlines(True))
        records = batch_log.aiperf_chunk_records(str(export))
        res = batch_log.pass_timeline(events, T, t[18], verify_rows=6, acceptance=3.5, records=records)
        w = res["summary"]
        assert w["rounds"] == 18 and w["kinds"]["mix"]["n"] == 3 and w["kinds"]["decode-only"]["n"] == 15
        assert w["kinds"]["prefill-only"]["n"] == 0 and abs(w["kinds"]["mix"]["p50"] - 1000) < 1
        assert w["cadence"]["decode_only_between_hist"] == {"4": 2}
        assert abs(w["cadence"]["seconds_between"]["mean"] - ((t[9] - t[4]) + (t[14] - t[9])) / 2) < 1e-6
        r0, r1 = res["per_rank"]["0"], res["per_rank"]["1"]
        fe = r0["fits"]["own_extend_by_own_tokens"]
        assert fe["n"] == 3 and abs(fe["a"] - 200) < 0.5 and abs(fe["b"] - 0.1) < 1e-4 and fe["rms"] < 1
        assert r0["carried"]["own_extend_prompt_tokens"]["p50"] == 8000 and r0["carried"]["own_extend_decode_rows"]["mean"] == 10
        assert r1["kinds"]["peer-held"]["n"] == 1 and r1["kinds"]["own-extend"]["n"] == 2
        assert r1["skew"]["decode-only"]["last"] == 15 and r1["skew"]["extend"]["last"] == 3 and r0["skew"]["extend"]["last"] == 0
        assert abs(r1["skew"]["decode-only"]["offset_ms"]["p50"] - 0.5) < 0.01
        assert r0["most_work"]["extend_rounds_with_most_prompt_tokens"] == 3
        assert r0["cadence"]["rounds_between_own_extends"]["mean"] == 4
        rec = res["reconciliation"]
        mean_ms = (15 * 100 + 3000) / 18
        assert abs(rec["predicted_pooled_ms_per_token"] - mean_ms / 3.5) < 1e-3
        assert abs(rec["unweighted_mean_round_over_acceptance"] - mean_ms / 3.5) < 1e-3
        assert abs(rec["parts_ms_per_token"]["mix"] - 3000 / 18 / 3.5) < 1e-3
        assert abs(rec["measured_pooled_ms_per_token"] - 4200 / 52) < 1e-3
        assert rec["rounds_seen"] > 0 and abs(rec["chunks_per_round"] - 15 / rec["rounds_seen"]) < 1e-9
        cd = batch_log.chunk_detail(records)
        assert cd["chunks_after_first"] == 15 and abs(cd["tokens_per_chunk_pooled"] - 52 / 15) < 1e-9
        hist = {h["lo"]: h["n"] for h in cd["gap_hist"]}
        assert hist == {100: 12, 600: 1, 1000: 2}
        cli = subprocess.run([sys.executable, str(HERE / "batch_log.py"), "itl-budget", str(log), "--window",
                              f"{T},{t[18]}", "--aiperf", str(export), "--acceptance", "3.5", "--timeline", "--json"],
                             capture_output=True, text=True, check=True)
        out = json.loads(cli.stdout)
        assert out["timeline"]["summary"]["kinds"]["mix"]["n"] == 3 and out["chunk_detail"]["chunks_after_first"] == 15
        text = subprocess.run([sys.executable, str(HERE / "batch_log.py"), "itl-budget", str(log), "--window",
                               f"{T},{t[18]}", "--aiperf", str(export), "--timeline"],
                              capture_output=True, text=True, check=True).stdout
        assert "pass timeline: 18 passes" in text and "reconciliation" in text and "chunk detail" in text
        only = subprocess.run([sys.executable, str(HERE / "batch_log.py"), "itl-budget", "--aiperf", str(export),
                               "--timeline", "--json"], capture_output=True, text=True, check=True)
        assert json.loads(only.stdout)["chunk_detail"]["requests"] == 1


def test_itl_budget_hold_replay_on_the_cli() -> None:
    """--timeline --carried-view --hold-replay (HOLD_REPLAY_RULE) through itl-budget on the itl-budget fixture: its 2
    Mix intervals (Mix passes of 1.0 and 0.6 s, then 4 decode-only passes of 0.1 s) at count floor 4 are replayed as
    recorded; a hold of 0 ms at floor 4 is the count gate (no change); a hold of 1,450 ms opens after 6 and 10
    decode-only passes (1.0 + 5 x 0.1 and 0.6 + 9 x 0.1 = 1.5 s read at the gather), each interval 1.6 s, and its
    change splits exactly into its three terms. Refused without --carried-view, --hold-mix-slope or --acceptance."""
    with tempfile.TemporaryDirectory() as d:
        log, _, t = _itl_budget_fixture(Path(d))
        cmd = [sys.executable, str(HERE / "batch_log.py"), "itl-budget", str(log), "--window", f"{T},{t[18]}",
               "--acceptance", "3.5", "--timeline", "--carried-view", "--hold-floor", "4", "--hold-mix-slope", "100",
               "--hold-replay", "h0=0", "--hold-replay", "h1450=1450"]
        out = json.loads(subprocess.run(cmd + ["--json"], capture_output=True, text=True, check=True).stdout)
        (hr,) = out["timeline"]["summary"]["carried_view"]["hold_replay"]
        assert hr["left_out"] == {"stall": 0, "no_decode": 0}
        assert hr["count"]["intervals"] == 2 and hr["count"]["decode_only_between"] == 4.0
        h0, h1450 = hr["holds"]
        assert h0["d_ms_per_token"] == 0.0 and h0["decode_only_between"] == 4.0
        assert h1450["decode_only_between"] == 8.0 and h1450["floor"] == 4
        assert abs(h1450["seconds_between"]["mean"] - 1.6) < 1e-5
        assert abs(sum(h1450["d_parts"].values()) - h1450["d_ms_per_token"]) < 1e-9
        text = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
        assert "time-held gate (HOLD_REPLAY_RULE)" in text and "| h1450 (hold 1450 ms, floor 4) | 2 | 8.00 |" in text
        for drop in ("--carried-view", "--hold-mix-slope", "--acceptance"):
            i = cmd.index(drop)
            bad = subprocess.run(cmd[:i] + cmd[i + (1 if drop == "--carried-view" else 2):], capture_output=True,
                                 text=True)
            assert bad.returncode == 2 and "--hold-replay needs --carried-view" in bad.stderr, (drop, bad.stderr)

def test_chunk_split_splits_a_pooled_itl_difference_exactly() -> None:
    """this run: 90 short gaps of 40 ms and 10 long of 600 over 350 tokens; ref: 95 short of 30 and 5 long of 500
    over 350 tokens: the four substituted terms sum to the difference, the tokens-a-chunk term is 0 at equal tokens,
    and the CLI reads the reference's chunk_gaps from an --out-json."""
    def cg(ns, ms, nl, ml, toks):
        return {"long_gap_ms": 250.0, "pooled_itl_ms": (ns * ms + nl * ml) / toks,
                "classes": {"short": {"n": ns, "mean": ms}, "long": {"n": nl, "mean": ml}}}
    a, b = cg(90, 40.0, 10, 600.0, 350), cg(95, 30.0, 5, 500.0, 350)
    cs = batch_log.chunk_split(a, b, "ref")
    assert abs(cs["difference_ms"] - (9600 / 350 - 5350 / 350)) < 1e-9
    assert abs(sum(t["ms_per_token"] for t in cs["terms"]) - cs["difference_ms"]) < 1e-9
    terms = {t["term"]: t for t in cs["terms"]}
    assert abs(terms["short_gap_length"]["ms_per_token"] - 0.9 * 10 / 3.5) < 1e-9
    assert abs(terms["long_gap_length"]["ms_per_token"] - 0.1 * 100 / 3.5) < 1e-9
    assert abs(terms["tokens_per_chunk"]["ms_per_token"]) < 1e-12
    with tempfile.TemporaryDirectory() as d:
        log, export, t = _itl_budget_fixture(Path(d))
        ref = Path(d) / "ref.json"
        ref.write_text(json.dumps({"chunk_gaps": cg(14, 50.0, 1, 500.0, 52)}))
        out = json.loads(subprocess.run([sys.executable, str(HERE / "batch_log.py"), "itl-budget", "--aiperf", str(export),
                                         "--chunk-split", f"v={ref}", "--json"], capture_output=True, text=True,
                                        check=True).stdout)
        assert out["chunk_split"]["ref"] == "v" and abs(out["chunk_split"]["ref_pooled_ms"] - 1200 / 52) < 1e-9


def test_chunk_split_repeatable_with_its_mean_and_split_mean() -> None:
    """--chunk-split twice: one split per reference and their term-by-term mean (split_mean), written by --split-json;
    split-mean averages two such files (each file's splits, or with --per-file-mean each file's own mean)."""
    def cg(ns, ms, nl, ml, toks):
        return {"long_gap_ms": 250.0, "pooled_itl_ms": (ns * ms + nl * ml) / toks,
                "classes": {"short": {"n": ns, "mean": ms}, "long": {"n": nl, "mean": ml}}}
    with tempfile.TemporaryDirectory() as d:
        log, export, t = _itl_budget_fixture(Path(d))
        refs = []
        for i, (ms, ml) in enumerate(((50.0, 500.0), (40.0, 450.0))):
            r = Path(d) / f"ref{i}.json"
            r.write_text(json.dumps({"chunk_gaps": cg(14, ms, 1, ml, 52)}))
            refs += ["--chunk-split", f"v{i}={r}"]
        sj = Path(d) / "split.json"
        out = subprocess.run([sys.executable, str(HERE / "batch_log.py"), "itl-budget", "--aiperf", str(export), *refs,
                              "--split-json", str(sj), "--name", "x"], capture_output=True, text=True, check=True).stdout
        assert "x chunk_split: mean over 2 splits (v0, v1)" in out
        sp = json.loads(sj.read_text())
        a, b = sp["splits"]["chunk_split"]
        m = sp["means"]["chunk_split"]
        assert abs(m["difference_ms"] - (a["difference_ms"] + b["difference_ms"]) / 2) < 1e-9
        assert abs(sum(t["ms_per_token"] for t in m["terms"]) - m["difference_ms"]) < 1e-9
        sj2 = Path(d) / "split2.json"
        sj2.write_text(json.dumps(dict(sp, name="y")))
        mm = json.loads(subprocess.run([sys.executable, str(HERE / "batch_log.py"), "split-mean", str(sj), str(sj2),
                                        "--json"], capture_output=True, text=True, check=True).stdout)
        assert mm["n"] == 4 and abs(mm["difference_ms"] - m["difference_ms"]) < 1e-9
        pm = json.loads(subprocess.run([sys.executable, str(HERE / "batch_log.py"), "split-mean", str(sj), str(sj2),
                                        "--per-file-mean", "--json"], capture_output=True, text=True, check=True).stdout)
        assert pm["n"] == 2 and pm["refs"] == ["x", "y"] and abs(pm["difference_ms"] - m["difference_ms"]) < 1e-9


def test_step_split_rebuilds_both_engines_and_splits_the_lengths_at_equal_work() -> None:
    """step_split: this run (s 0.1 of rows in Mix passes of 600 ms, decode-only 40 ms, acceptance 3.5) against a
    reference (s 0.08, 540 and 32 ms, 3.5): the four substituted terms sum to the difference of the two rebuilt
    figures; each length term splits by the fits at the row-weighted work into equal work, work carried and rest."""
    k = 3.5
    rows_d, rows_m, n_m = 9000.0, 1000.0, 10      # summed decode rows over the decode-only and the Mix passes
    tl = {"reconciliation": {"acceptance": k, "decode_rows_summed": rows_d + rows_m,
                             "parts_ms_per_token": {"mix": 0.1 * 600.0 / k, "prefill-only": 0.0,
                                                    "decode-only": 0.9 * 40.0 / k},
                             "rows_per_round": {"mix": rows_m / n_m}, "predicted_pooled_ms_per_token": (60.0 + 36.0) / k,
                             "measured_pooled_ms_per_token": 27.5, "host_gap_excess_ms_per_token": 0.01},
          "summary": {"kinds": {"mix": {"n": n_m, "per_s": 1.0}},
                      "fits": {"decode_by_sum_rows": {"a": 20.0, "b": 0.02}, "extend_by_sum_tokens": {"a": 300.0, "b": 0.0015}},
                      "carried": {"decode-only": {"decode_rows_sum": {"mean": 900.0}, "decode_rows_sum_row_weighted": 1000.0},
                                  "mix": {"prompt_tokens_sum": {"mean": 200000.0}, "prompt_tokens_sum_row_weighted": 200000.0}},
                      "cadence": {"decode_only_between": {"mean": 14.0}, "seconds_between": {"mean": 1.1}}}}
    vs = {"dp_steps": {"row_weighted_pooled": {"prompt": {"row_share": 0.08, "ms": 540.0},
                                               "decode_only": {"row_share": 0.92, "ms": 32.0},
                                               "per_token": {"acceptance": k, "ms_per_token": (0.08 * 540 + 0.92 * 32) / k}},
                       "fits": {"decode_by_sum_rows": {"a": 12.0, "b": 0.025}, "prompt_by_sum_tokens": {"a": 400.0, "b": 0.0007}},
                       "kinds": {"decode_only": {"steps": 90, "sum_decode_rows": {"mean": 700.0},
                                                 "sum_decode_rows_row_weighted": 800.0},
                                 "prompt": {"steps": 10, "per_s": 0.9, "sum_prompt_tokens": {"mean": 200000.0},
                                            "sum_prompt_tokens_row_weighted": 200000.0}}},
          "ranks": {"0": {"not_in_a_step_share": 0.001, "prompt_spacing_steps": {"mean": 10.0}}}}
    ss = batch_log.step_split(tl, vs, "v")
    assert abs(ss["difference_ms"] - (96.0 - (0.08 * 540 + 0.92 * 32)) / k) < 1e-9
    assert abs(sum(t["ms_per_token"] for t in ss["terms"]) - ss["difference_ms"]) < 1e-9
    d = {t["term"]: t for t in ss["terms"]}
    assert abs(d["decode_only_length"]["ms_per_token"] - 0.9 * 8.0 / k) < 1e-9
    # at 800 rows: this fit 36, the reference's 32: 4 ms a pass; this fit at 1000 rows 40: 4 ms carried; rest 0
    assert abs(d["decode_only_length"]["equal_work_ms_a_pass"] - 4.0) < 1e-9
    assert abs(d["decode_only_length"]["work_ms_a_pass"] - 4.0) < 1e-9
    assert abs(d["decode_only_length"]["rest_ms_per_token"]) < 1e-9
    assert abs(d["mix_length"]["equal_work_ms_a_pass"] - (600.0 - 540.0)) < 1e-9 and d["mix_length"]["work_ms_a_pass"] == 0.0
    assert abs(d["mix_row_share"]["ms_per_token"] - 0.02 * (540 - 32) / k) < 1e-9
    assert abs(d["acceptance"]["ms_per_token"]) < 1e-12
    assert ss["x"] == "row-weighted" and ss["cadence"]["ref_dp_steps_between_prompt"] == 10.0
    assert abs(ss["this_measured_minus_rebuilt_ms"] - (27.5 - 96.0 / k)) < 1e-9
    assert "| decode_only_length | 40.0000 | 32.0000 |" in batch_log.render_step_split(ss, "x")
    assert batch_log._row_weighted_work([(10.0, 1.0), (20.0, 3.0)]) == {
        "prompt_tokens_sum_row_weighted": 17.5, "decode_rows_sum_row_weighted": 2.5}


def test_step_split_against_another_tokenspeed_run() -> None:
    """step_split with another TokenSpeed run's itl-budget --timeline --out-json as the reference: the reference's s,
    LM, LD, fits and x are read as this run's (s 0.1, 600 / 40 ms against s 0.08, 590 / 39 ms, acceptance 3.5); the
    terms sum to the difference, the length terms split at the reference's row-weighted work, the cadence beside it is
    both runs' own; the CLI takes the reference's --out-json and writes the split."""
    k = 3.5

    def tl(s, lm, ld, fd, fm, xr, xt, between, per_s):
        rows_m, n_m = 1000.0, 10
        rows = rows_m / s
        return {"reconciliation": {"acceptance": k, "decode_rows_summed": rows,
                                   "parts_ms_per_token": {"mix": s * lm / k, "prefill-only": 0.0,
                                                          "decode-only": (1 - s) * ld / k},
                                   "rows_per_round": {"mix": rows_m / n_m},
                                   "predicted_pooled_ms_per_token": (s * lm + (1 - s) * ld) / k,
                                   "measured_pooled_ms_per_token": 27.0, "host_gap_excess_ms_per_token": 0.02},
                "summary": {"kinds": {"mix": {"n": n_m, "per_s": per_s}},
                            "fits": {"decode_by_sum_rows": fd, "extend_by_sum_tokens": fm},
                            "carried": {"decode-only": {"decode_rows_sum": {"mean": xr - 50.0},
                                                        "decode_rows_sum_row_weighted": xr},
                                        "mix": {"prompt_tokens_sum": {"mean": xt}, "prompt_tokens_sum_row_weighted": xt}},
                            "cadence": {"decode_only_between": {"mean": between}, "seconds_between": {"mean": 1.0 / per_s}}}}
    this = tl(0.1, 600.0, 40.0, {"a": 20.0, "b": 0.02}, {"a": 300.0, "b": 0.0015}, 1000.0, 200000.0, 16.0, 0.95)
    ref = tl(0.08, 590.0, 39.0, {"a": 19.0, "b": 0.02}, {"a": 290.0, "b": 0.0015}, 1000.0, 200000.0, 14.0, 1.0)
    ss = batch_log.step_split(this, {"timeline": ref}, "a")
    p0, p1 = (0.1 * 600 + 0.9 * 40) / k, (0.08 * 590 + 0.92 * 39) / k
    assert ss["ref_engine"] == "tokenspeed" and abs(ss["difference_ms"] - (p0 - p1)) < 1e-9
    assert abs(sum(t["ms_per_token"] for t in ss["terms"]) - ss["difference_ms"]) < 1e-9
    t = {x["term"]: x for x in ss["terms"]}
    assert abs(t["decode_only_length"]["ms_per_token"] - 0.9 * 1.0 / k) < 1e-9
    # equal x: the whole length difference is at equal work (fits 1 ms and 10 ms apart), nothing carried
    assert abs(t["decode_only_length"]["equal_work_ms_a_pass"] - 1.0) < 1e-9
    assert abs(t["decode_only_length"]["work_ms_a_pass"]) < 1e-12
    assert abs(t["mix_length"]["equal_work_ms_a_pass"] - 10.0) < 1e-9
    assert abs(t["mix_row_share"]["ms_per_token"] - 0.02 * (590 - 39) / k) < 1e-9
    assert ss["x"] == "row-weighted" and ss["cadence"]["ref_decode_only_between"] == 14.0
    assert ss["cadence"]["this_mix_per_s"] == 0.95 and ss["cadence"]["ref_mix_per_s"] == 1.0
    assert ss["ref_measured_ms"] == 27.0 and ss["ref_host_gap_excess_ms_per_token"] == 0.02
    text = batch_log.render_step_split(ss, "x")
    assert "against a's passes" in text and "ref 14.00, 1.000 s, 1.000" in text
    with tempfile.TemporaryDirectory() as d:
        log, export, t = _itl_budget_fixture(Path(d))
        bl = [sys.executable, str(HERE / "batch_log.py"), "itl-budget", str(log), "--window", f"{T},{t[18]}",
              "--aiperf", str(export), "--acceptance", "3.5", "--timeline"]
        rj = Path(d) / "ref.json"
        subprocess.run(bl + ["--out-json", str(rj)], capture_output=True, text=True, check=True)
        sj = Path(d) / "split.json"
        out = subprocess.run(bl + ["--step-split", f"same={rj}", "--split-json", str(sj), "--name", "x"],
                             capture_output=True, text=True)
        assert out.returncode == 0, out.stderr
        assert "against same's passes" in out.stdout
        sp = json.loads(sj.read_text())["splits"]["step_split"][0]
        assert sp["ref_engine"] == "tokenspeed" and abs(sp["difference_ms"]) < 1e-12
        # the fixture's decode-only passes all carry 20 rows: no decode-only fit, so that term stays unsplit
        assert sp["terms"][0]["split"] == "no fit" and "equal_work_ms_per_token" not in sp["terms"][0]
        assert abs(sp["terms"][1]["equal_work_ms_a_pass"]) < 1e-9


def test_step_split_pool_reads_every_reference_at_this_runs_work() -> None:
    """step_split_pool (STEP_SPLIT_POOL_RULE) by hand: this run s 0.1, acceptance 3.5, decode-only fit 20 + 0.02 x at
    x 1,000 rows = 40.0 ms; three references' fits at that x (their own x 900 rows, not used): 19 + 0.02 x = 39.0,
    19.5 + 0.0205 x = 40.0, 18.6 + 0.021 x = 39.6; mean 39.533333, d +0.466667, sd sqrt(0.506667 / 2) = 0.503322,
    SE = sd sqrt(4/3) = 0.581187, d per output token 0.9 x 0.466667 / 3.5 = 0.12. Mix at 200,000 prompt tokens: this
    300 + 0.0015 x = 600, references 590, 590, 600 (290 + 0.0015 x, 310 + 0.0014 x, 280 + 0.0016 x): mean 593.333333,
    d +6.666667, sd 5.773503, SE 6.666667, per token 0.1 x 6.666667 / 3.5 = 0.190476. The CLI's --step-split-pool on
    the itl-budget fixture against itself twice: d 0, sd 0; a reference that is no --timeline result is refused."""
    def tl(fd, fm, xr, xt, s=0.1, k=3.5):
        rows_m, n_m = 1000.0, 10
        return {"reconciliation": {"acceptance": k, "decode_rows_summed": rows_m / s,
                                   "parts_ms_per_token": {"mix": s * 600.0 / k, "decode-only": (1 - s) * 40.0 / k},
                                   "rows_per_round": {"mix": rows_m / n_m}, "predicted_pooled_ms_per_token": 27.0},
                "summary": {"kinds": {"mix": {"n": n_m, "per_s": 1.0}},
                            "fits": {"decode_by_sum_rows": fd, "extend_by_sum_tokens": fm},
                            "carried": {"decode-only": {"decode_rows_sum": {"mean": xr}, "decode_rows_sum_row_weighted": xr},
                                        "mix": {"prompt_tokens_sum": {"mean": xt}, "prompt_tokens_sum_row_weighted": xt}}}}
    this = tl({"a": 20.0, "b": 0.02}, {"a": 300.0, "b": 0.0015}, 1000.0, 200000.0)
    refs = [(lab, {"timeline": tl({"a": a, "b": b}, {"a": ma, "b": mb}, 900.0, 180000.0)})
            for lab, a, b, ma, mb in (("r1", 19.0, 0.02, 290.0, 0.0015), ("r2", 19.5, 0.0205, 310.0, 0.0014),
                                      ("r3", 18.6, 0.021, 280.0, 0.0016))]
    sp = batch_log.step_split_pool(this, refs, "REP")
    dec, mix = sp["rows"]
    assert (dec["kind"], dec["x"], dec["n"], sp["x"]) == ("decode-only", 1000.0, 3, "row-weighted")
    assert [round(r["ms_at_x"], 9) for r in dec["refs"]] == [39.0, 40.0, 39.6] and abs(dec["this_ms"] - 40.0) < 1e-9
    assert abs(dec["mean_ms"] - 39.533333) < 1e-6 and abs(dec["d_ms"] - 0.466667) < 1e-6
    assert abs(dec["sd_ms"] - 0.503322) < 1e-6 and abs(dec["se_ms"] - 0.581187) < 1e-6
    assert abs(dec["d_ms_per_token"] - 0.12) < 1e-9
    assert [round(r["ms_at_x"], 9) for r in mix["refs"]] == [590.0, 590.0, 600.0]
    assert abs(mix["d_ms"] - 6.666667) < 1e-6 and abs(mix["sd_ms"] - 5.773503) < 1e-6
    assert abs(mix["se_ms"] - 6.666667) < 1e-6 and abs(mix["d_ms_per_token"] - 0.190476) < 1e-6
    text = batch_log.render_step_split_pool(sp, "x")
    assert "| decode-only | 1,000.0 | 40.000 | 39.000 | 40.000 | 39.600 | 39.533 | +0.467 | 0.503 | 0.581 | +0.1200 |" in text
    try:
        batch_log.step_split_pool(this, [("v", {"dp_steps": {}})], "REP")
    except ValueError as e:
        assert "v is not an itl-budget --timeline --out-json result" in str(e)
    else:
        raise AssertionError("a vLLM reference was taken")
    with tempfile.TemporaryDirectory() as d:
        log, export, t = _itl_budget_fixture(Path(d))
        bl = [sys.executable, str(HERE / "batch_log.py"), "itl-budget", str(log), "--window", f"{T},{t[18]}",
              "--aiperf", str(export), "--acceptance", "3.5", "--timeline"]
        rj = Path(d) / "ref.json"
        subprocess.run(bl + ["--out-json", str(rj)], capture_output=True, text=True, check=True)
        oj = Path(d) / "out.json"
        out = subprocess.run(bl + ["--step-split-pool", f"P=a={rj},b={rj}", "--name", "x", "--out-json", str(oj)],
                             capture_output=True, text=True)
        assert out.returncode == 0, out.stderr
        assert "## x pass length at equal work against pool P (the mean of 2 runs' fits" in out.stdout
        mixrow = json.loads(oj.read_text())["step_split_pool"][0]["rows"][1]
        assert mixrow["kind"] == "Mix" and abs(mixrow["d_ms"]) < 1e-9 and abs(mixrow["sd_ms"]) < 1e-9
        assert json.loads(oj.read_text())["step_split_pool"][0]["rows"][0]["split"] == "no fit"  # 20 rows each
        bad = subprocess.run(bl[:3] + ["--window", f"{T},{t[18]}", "--step-split-pool", f"P={rj}"],
                             capture_output=True, text=True)
        assert bad.returncode == 2 and "needs LOG and --timeline" in bad.stderr


STEP_SPLIT = HERE / "fixtures" / "step-split"


def test_step_split_reproduces_r5_splits_figures_on_its_kept_points() -> None:
    """step_split against another TokenSpeed run on fixtures/step-split (README: itl-budget --timeline --out-json of
    request r5-split's kept points s1, s2, s3, cut to the fields step_split reads) gives r5-split's figures: decode-only
    at equal rows with passes >= 68 ms out of the fits, s2 - s1 +0.056 and s3 - s2 -0.195 ms a pass (with them in,
    -0.305 and -0.202); Mix at equal summed prompt tokens at --fit-max-ms 3000, +0.77 and +2.46 ms a pass. At 68 ms
    the Mix fit of s2 and s3 holds one pass (a null), so that term stays whole ("no fit"); the terms sum to the
    rebuilt difference, -0.172 and +0.041 ms per output token, both runs' host-gap excess beside it."""
    def tl(fm, s):
        return json.loads((STEP_SPLIT / f"tl{fm}-{s}.json").read_text())

    want = {  # (this, ref): fit-max-ms -> (decode-only, Mix) ms a pass at the reference's work, None: no fit
        ("s2", "s1"): {68: (0.055888, None), 3000: (-0.305464, 0.771251)},
        ("s3", "s2"): {68: (-0.195267, None), 3000: (-0.202048, 2.455264)},
    }
    diff = {("s2", "s1"): -0.171799, ("s3", "s2"): 0.041268}
    hge = {"s1": 0.116, "s2": 0.018, "s3": 0.016}
    for (x, y), by_fm in want.items():
        for fm, (dec, mix) in by_fm.items():
            ss = batch_log.step_split(tl(fm, x)["timeline"], tl(fm, y), y)
            assert ss["ref_engine"] == "tokenspeed" and ss["x"] == "row-weighted"
            assert abs(ss["difference_ms"] - diff[(x, y)]) < 1e-6
            assert abs(sum(t["ms_per_token"] for t in ss["terms"]) - ss["difference_ms"]) < 1e-12
            t = {u["term"]: u for u in ss["terms"]}
            assert abs(t["decode_only_length"]["equal_work_ms_a_pass"] - dec) < 1e-6
            if mix is None:
                assert t["mix_length"]["split"] == "no fit" and "equal_work_ms_a_pass" not in t["mix_length"]
            else:
                assert abs(t["mix_length"]["equal_work_ms_a_pass"] - mix) < 1e-6
            assert round(ss["this_host_gap_excess_ms_per_token"], 3) == hge[x]
            assert round(ss["ref_host_gap_excess_ms_per_token"], 3) == hge[y]
            text = batch_log.render_step_split(ss, x)
            assert f"against {y}'s passes" in text
    # r5-split's table, as it printed them
    s21 = batch_log.step_split(tl(68, "s2")["timeline"], tl(68, "s1"), "s1")
    assert round(s21["terms"][0]["equal_work_ms_a_pass"], 3) == 0.056
    s32 = batch_log.step_split(tl(3000, "s3")["timeline"], tl(3000, "s2"), "s2")
    assert round(s32["terms"][1]["equal_work_ms_a_pass"], 2) == 2.46


def test_itl_budget_rebuilds_the_itl_of_a_round_budget() -> None:
    """The round budget (decode-only and Mix rounds, per-rank own-extend and peer-held rounds, lockstep own gaps), the
    Mix-round fit (0.1 ms a prompt token over 200 ms), the rebuilt ITL (mean round / acceptance) and the request's
    chunk gaps: 3 mixed of 1.0, 0.6, 1.4 s and 12 decode of 0.1 s over 52 tokens; the no-Mix prediction puts each
    mixed gap at the decode median; a what-if halves every gap; the CLI's chunk-gaps-only mode reads the export alone."""
    with tempfile.TemporaryDirectory() as d:
        log, export, t = _itl_budget_fixture(Path(d))
        events = batch_log.parse_lines(open(log).read().splitlines(True))
        records = batch_log.aiperf_chunk_records(str(export))
        assert len(records) == 1 and records[0]["osl"] == 53 and len(records[0]["icl_ms"]) == 15  # warm-up left out
        assert "icl_ms" not in batch_log.aiperf_request_records(str(export))[0]  # the reader's default rows unchanged
        res = batch_log.itl_budget(events, T, t[18], records, acceptance=3.5, scales=(("half", 0.5, 0.5),))
        b = res["budget"]
        assert b["rounds"] == 18 and b["mixed"]["n"] == 3 and b["decode_only"]["n"] == 15
        assert abs(b["mixed"]["p50"] - 1000) < 1 and abs(b["decode_only"]["p50"] - 100) < 1
        assert abs(b["mean_round_ms"] - (15 * 100 + 3000) / 18) < 1
        r0, r1 = res["per_rank"]["0"], res["per_rank"]["1"]
        assert r0["own-extend"]["n"] == 3 and r1["own-extend"]["n"] == 2 and r1["peer-held"]["n"] == 1
        assert abs(r1["own_gap_ms"]["peer-held"]["p50"] - 600) < 1  # rank 1 decodes alone yet waits rank 0's round
        assert res["lockstep"]["ranks_per_round"] == {2: 18}
        f = res["mix_fit"]["by_max"]
        assert abs(f["b"] - 0.1) < 1e-3 and abs(f["a"] - 200) < 0.5 and f["r2"] > 0.999
        it = res["itl"]
        assert abs(it["rebuilt_mean_itl_ms"] - b["mean_round_ms"] / 3.5) < 1e-6
        assert it["requests"] == 1 and abs(it["aiperf_itl_ms"]["p50"] - 4200 / 52) < 1e-6
        g = it["chunk_gaps"]
        assert g["mixed"]["n"] == 3 and g["decode"]["n"] == 12
        assert abs(g["mixed"]["share_of_decode_time"] - 3000 / 4200) < 1e-9
        assert abs(it["no_mix_prediction_itl_ms"]["p50"] - 1500 / 52) < 1e-6
        assert abs(it["scaled_predictions"]["half"]["p50"] - 2100 / 52) < 1e-6
        assert it["mix_rounds_per_request"]["p50"] == 3 and abs(it["chunks_per_round"]["p50"] - 1.0) < 0.1
        cg = res["chunk_gaps"]
        assert cg["classes"]["long"]["n"] == 3 and abs(cg["pooled_itl_ms"] - 4200 / 52) < 1e-6
        ref = {"classes": {"short": {"p50": 50.0}, "long": {"p50": 500.0}}}
        lab, fd, fm = batch_log.scale_factors(("ref", ref, "decode"), 100.0, 1000.0)
        assert (lab, fd, fm) == ("ref", 0.5, 1.0)
        assert batch_log.scale_factors(("ref", ref, "mixed"), 100.0, 1000.0) == ("ref", 1.0, 0.5)
        assert batch_log.scale_factors(("ref", ref, "both"), 100.0, 1000.0) == ("ref", 0.5, 0.5)
        cli = subprocess.run([sys.executable, str(HERE / "batch_log.py"), "itl-budget", "--aiperf", str(export),
                              "--long-gap-ms", "250", "--json"], capture_output=True, text=True, check=True)
        only = json.loads(cli.stdout)
        assert only["classes"]["long"]["n"] == 3 and only["requests"] == 1
        full = subprocess.run([sys.executable, str(HERE / "batch_log.py"), "itl-budget", str(log), "--window",
                               f"{ts(T)},{ts(t[18])}", "--aiperf", str(export), "--acceptance", "3.5",
                               "--scale-gaps", "half=0.5:0.5"], capture_output=True, text=True, check=True).stdout
        assert "prediction half" in full and "| mixed | 3 |" in full


def test_chunk_positions_split_finished_requests_at_the_cap() -> None:
    """step-makeup --chunk-positions: each finished request computes [cached, prompt) in chunks of at most CAP
    starting at its cached tokens; percentiles are token-weighted, mean_mid the mean position of a computed token."""
    lines = [
        '[ts] 2026-12-11T10:00:00.000000Z  INFO ts_control::output: event=ts_request_finished rid="a" role=Plain '
        'prompt_tokens=20000 completion_tokens=5 finish_reason="stop" cached_tokens=0',
        '[ts] 2026-12-11T10:00:01.000000Z  INFO ts_control::output: event=ts_request_finished rid="b" role=Plain '
        'prompt_tokens=100000 completion_tokens=5 finish_reason="stop" cached_tokens=96000',
        '[ts] 2026-12-11T10:00:02.000000Z  INFO ts_control::output: event=ts_request_finished rid="c" role=Plain '
        'prompt_tokens=500 completion_tokens=5 finish_reason="stop" cached_tokens=500',
        '[ts] 2026-12-11T11:00:02.000000Z  INFO ts_control::output: event=ts_request_finished rid="d" role=Plain '
        'prompt_tokens=9000 completion_tokens=5 finish_reason="stop" cached_tokens=0']
    reqs = batch_log.request_lines(lines)
    start = batch_log.request_lines(lines[:1])[0]["ts"]
    res = batch_log.chunk_positions(reqs, start, start + 60, 8192)
    # a: [0, 8192) [8192, 16384) [16384, 20000); b: [96000, 100000); c: fully cached; d: outside the window
    assert res["requests_finished"] == 3 and res["chunks"] == 4 and res["computed_tokens"] == 24000
    assert res["full_cap_chunks"] == 2 and res["start_max"] == 96000
    assert res["start_token_weighted"]["p10"] == 0 and res["start_token_weighted"]["p50"] == 8192
    assert res["start_token_weighted"]["p90"] == 96000
    mid = (8192 * 4096 + 8192 * (8192 + 4096) + 3616 * (16384 + 1808) + 4000 * (96000 + 2000)) / 24000
    assert abs(res["mean_mid"] - mid) < 1e-6
    assert res["size_by_kib"]["<4k"] == 2 and res["size_by_kib"]["<8k"] == 0
    fc = res["first_chunk_after_prefix"]
    assert fc["requests"] == 1 and fc["mean_tokens"] == 4000 and fc["prefix_weighted_mean_tokens"] == 4000
    assert "chunk positions" in batch_log.render_chunk_positions(res)
    assert res["size_by_kib"]["<1k"] == 0 and len(res["size_by_kib"]) == 8
    empty = batch_log.chunk_positions(reqs, start + 3600, start + 3601, 8192)
    assert empty["chunks"] == 0 and empty["mean_mid"] is None and empty["full_cap_token_share"] is None
    assert "0 chunks" in batch_log.render_chunk_positions(empty)
    assert len(batch_log.chunk_positions(reqs, start, start + 60, 5000)["size_by_kib"]) == 5


def test_step_makeup_cli_adds_chunk_positions() -> None:
    """step-makeup LOG --window ... --chunk-positions CAP: the step table as before, then the chunk-position table
    of the finished-request lines inside the window (ts_control's UTC stamps against the window's)."""
    fin = ('[ts] 2026-12-09T03:30:{s}.000000Z  INFO ts_control::output: event=ts_request_finished rid="{r}" '
           'role=Plain prompt_tokens={p} completion_tokens=5 finish_reason="stop" cached_tokens={k}')
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "server.stderr.log"
        log.write_text(STEPS_FIXTURE.read_text() + "\n".join([
            fin.format(s="06", r="a", p=20000, k=0), fin.format(s="07", r="b", p=100000, k=96000),
            fin.format(s="09", r="c", p=9000, k=0)]) + "\n")
        base = [sys.executable, str(HERE / "batch_log.py"), "step-makeup", str(log), "--window", STEPS_WINDOW,
                "--verify-rows", "6", "--log-utc-offset=-05:00"]
        plain = subprocess.run(base, capture_output=True, text=True, check=True).stdout
        out = subprocess.run(base + ["--chunk-positions", "8192"], capture_output=True, text=True, check=True).stdout
        assert out.startswith(plain.rstrip("\n")) and "chunk positions" not in plain
        assert "## prefill chunk positions (cap 8192): 2 requests finished, 4 chunks, 24,000 computed tokens" in out
        res = json.loads(subprocess.run(base + ["--chunk-positions", "8192", "--json"], capture_output=True, text=True,
                                        check=True).stdout)
        assert res["chunk_positions"]["start_max"] == 96000 and res["chunk_positions"]["cap"] == 8192


def test_chunk_positions_refusals() -> None:
    """--chunk-positions CAP: a positive cap, and only on a TokenSpeed log."""
    for args in (["--chunk-positions", "0"], ["--engine", "vllm", "--server-metrics", "x.json", "--chunk-positions",
                                              "8192"]):
        done = subprocess.run([sys.executable, str(HERE / "batch_log.py"), "step-makeup", *args],
                              capture_output=True, text=True)
        assert done.returncode == 2 and "--chunk-positions" in done.stderr, done.stderr


def test_dp_rows_per_round_bins_caps_and_route_sim() -> None:
    # Four decode-only rounds 0.1 s apart over ranks 0-2 (rows 10/20/30, 10/20/30, 12/12/12, 30/0/0 with contexts), a
    # Mix round (rank 2 extends 4 of its 10 running), a round without rank 2 (not counted), and lines outside the window.
    plan = [(10, 20, 30), (10, 20, 30), (12, 12, 12), (30, 0, 0)]
    lines = []
    for i, rows in enumerate(plan):
        for r, n in enumerate(rows):
            lines.append(batch(T + 0.1 * i + 0.001 * r, "Decode", r, running_req=n, seq=1000.0, queue_req=r))
    lines += [batch(T + 0.5, "Decode", 0, running_req=5), batch(T + 0.501, "Decode", 1, running_req=5),
              batch(T + 0.502, "Mix", 2, running_req=10, new_seq=4, new_token=100)]
    lines += [batch(T + 0.6, "Decode", 0, running_req=9), batch(T + 0.601, "Decode", 1, running_req=9)]
    lines += [batch(T + 20, "Decode", r, running_req=99) for r in range(3)]
    res = batch_log.dp_rows(batch_log.parse_lines(lines), T - 1, T + 10, bin_s=1.0, caps=(20,))
    assert res["ranks"] == [0, 1, 2] and res["rounds_without_every_rank"] == 1
    d, m = res["kinds"]["decode-only"], res["kinds"]["mix"]
    assert d["samples"] == 4 and m["samples"] == 1 and m["dp_max"] == 6 and m["rows_per_rank"] == 16 / 3
    # maxima 30, 30, 12, 30; means 20, 20, 12, 10; extra rows 10, 10, 0, 20
    assert d["dp_max"] == 25.5 and d["rows_per_rank"] == 15.5 and d["max_over_mean"] == 102 / 62
    assert d["padding_per_rank"] == 10.0 and d["extra_rows"]["max"] == 20 and d["max_minus_min"]["mean"] == 17.5
    # most-rows rank 2, 2, 0 (tie: the lowest), 0: the same in 2 of 3 pairs, runs 2 and 2
    assert d["same_top_rank_next"] == 2 / 3 and d["top_rank_run_mean"] == 2.0
    assert d["per_rank"]["2"] == {"rows_mean": 18.0, "top_share": 0.75, "context_k_mean": 18.0, "context_top_share": 0.5}
    assert d["context"]["samples"] == 4 and d["context"]["context_top_is_rows_top"] == 1.0
    assert [b["share"] for b in d["by_extra_rows"]] == [0.25, 0.0, 0.5, 0.0, 0.25, 0.0]
    assert res["decode_lines"]["2"]["queue_mean"] == 2.0 and res["decode_lines"]["0"]["lines"] == 6
    assert res["bins"]["samples"] == 1 and res["bins"]["per_rank"]["2"]["rows_mean"] == 18.0
    c = res["caps"]["20"]
    assert c["dp_max"] == 18.0 and c["rows_above_cap_share"] == 30 / 186
    md = "\n".join(batch_log.dp_rows_markdown(dict(window="w", **res)))
    assert "| decode-only | 4 | 15.5 | 25.5 |" in md and "rows capped at 20" in md and "1 s bins" in md
    # route-sim: two sessions of one request each and a third later; min_load places the second on rank 1 (rank 0
    # has one in flight), hash keeps a session's requests together
    recs = [dict(cid="a", start=T, end=T + 4, ttft_s=0.5, phase="profiling", isl=1000),
            dict(cid="b", start=T + 1, end=T + 4, ttft_s=0.5, phase="profiling", isl=3000),
            dict(cid="a", start=T + 5, end=T + 6, ttft_s=0.0, phase="profiling", isl=2000)]
    sim = batch_log.dp_rows_route_sim([dict(r) for r in recs], [0, 1], "min_load")
    assert sim["placed"] == {"0": {"sessions": 1, "requests": 2}, "1": {"sessions": 1, "requests": 1}}
    assert sim["samples"] == 7 and sim["dp_max"] == 4 / 7   # rank maxima 0, 1, 1, 1, 0, 1, 0 at T..T+6
    assert sim["context"]["samples"] == 7 and sim["per_rank"]["1"]["context_k_mean"] == 6 / 7
    mt = batch_log.dp_rows_route_sim([dict(r) for r in recs], [0, 1], "min_tokens")
    assert mt["placed"]["1"]["sessions"] == 1   # rank 0 holds 1000 tokens in flight when b arrives
    h = batch_log.dp_rows_route_sim([dict(r) for r in recs], [0, 1], "hash", seed=3)
    assert sum(v["sessions"] for v in h["placed"].values()) == 2
    with tempfile.TemporaryDirectory() as tdir:
        log = Path(tdir) / "server.log"
        log.write_text("".join(lines))
        out = subprocess.run([sys.executable, str(HERE / "batch_log.py"), "dp-rows", str(log), "--window",
                              f"w={ts(T - 1)},{ts(T + 10)}", "--json"], capture_output=True, text=True, check=True)
        assert json.loads(out.stdout)["kinds"]["decode-only"]["samples"] == 4
        exp = Path(tdir) / "metrics.json"
        exp.write_text(json.dumps({"metrics": {"vllm:num_requests_running": {"series": [
            {"endpoint_url": "u", "labels": {"engine": str(e)},
             "timeslices": [{"start_ns": 0, "avg": 10.0 * (e + 1)}, {"start_ns": 10**9, "avg": 5.0}]}
            for e in range(2)]}}}))
        g = batch_log.dp_rows_metrics(str(exp), "vllm:num_requests_running", "engine")
        assert g["samples"] == 2 and g["slice_s"] == 1.0 and g["dp_max"] == 12.5 and g["per_rank"]["1"]["top_share"] == 1.0


def test_dp_rows_route_sim_cli_needs_ranks_and_heads_its_context_column() -> None:
    """dp-rows --route-sim: the ranks are given (no layout's DP size is a default), and the markdown's context column
    has a header of its own."""
    recs = [{"metadata": dict(x_correlation_id=c, benchmark_phase="profiling", request_start_ns=int((T + s0) * 1e9),
                              request_end_ns=int((T + s1) * 1e9)),
             "metrics": {"time_to_first_token": {"value": 500.0}, "input_sequence_length": {"value": 1000}}}
            for c, s0, s1 in (("a", 0, 4), ("b", 1, 4), ("a", 5, 6))]
    with tempfile.TemporaryDirectory() as tdir:
        exp = Path(tdir) / "profile_export.jsonl"
        exp.write_text("".join(json.dumps(r) + "\n" for r in recs))
        base = [sys.executable, str(HERE / "batch_log.py"), "dp-rows", "--route-sim", str(exp)]
        done = subprocess.run(base, capture_output=True, text=True)
        assert done.returncode == 2 and "--route-sim needs --ranks N" in done.stderr, done.stderr
        out = subprocess.run(base + ["--ranks", "2", "--policy", "min_load"], capture_output=True, text=True,
                             check=True).stdout.splitlines()
        assert len(out) == 3 and out[0].endswith("| context max / mean, most-context rank's extra k tokens |")
        assert out[1].count("---") == 11 and out[2].count("|") == out[0].count("|")
        done = subprocess.run([sys.executable, str(HERE / "batch_log.py"), "dp-rows", str(exp), "--window",
                               f"w={ts(T - 1)},{ts(T + 10)}", "--engine", "vllm"], capture_output=True, text=True)
        assert done.returncode == 2 and "--server-metrics" in done.stderr, done.stderr


# Startup lines as TokenSpeed b6949c1e and vLLM 0.34.0rc1.dev1133 (image deepseek-v41-flash-8a13616) print them,
# shortened to the parts the rules read.
TS_STARTUP = [
    "[ts]   Attention: tp=1  kvp=1  qcp=1  dp=8  head_tp=1\n",
    "[ts] [2026-12-16 04:16:14,171  ATTN TP RANK 0] - INFO - trtllm one-shot all-reduce for group (0, 1): "
    "unavailable (NCCL fallback) (distributed_initializer.py:309)\n",
    "[ts]   0%|  | 0/5 [00:00<?, ?it/s][2026-12-16 04:17:02 ATTN TP RANK 0] - INFO - Capturing batches: "
    "[160, 107, 54] (forward_step.py:685)\r100%| 5/5\n",
    "[ts] [2026-12-16 04:17:20 ATTN TP RANK 0] - INFO - Capturing batches: [3, 2, 1] (forward_step.py:685)\n",
    "[ts] [2026-12-16 04:17:21 ATTN TP RANK 0] - INFO - prefill breakable graph: captured decoder buckets "
    "[1, 2, 8192] (segments=39, shared across token buckets) (prefill_graph.py:947)\n",
    "[ts] 2026-12-16T09:20:21.656113Z  INFO _host: serving rank=4 engine_index=4 in_flight_depth=1\n",
    "[ts] [2026-12-16 04:20:21 ATTN TP RANK 0] - WARNING - Synthetic acceptance length 3.5100 enabled "
    "(server_args.py:2434)\n",
    "[ts] 2026-12-16T09:22:12.925827Z  INFO ts_control::batch_log: Prefill batch. #dp-rank: 0, #new-seq: 1, "
    "#new-token: 20837, #cached-token: 0, #running-req: 1, #queue-req: 0, #capped-req: 0\n",
    "[ts] [2026-12-16 04:22:13 ATTN TP RANK 0] - WARNING - after the first batch line (server_args.py:1)\n",
]
VLLM_STARTUP = [
    "\x1b[2m2026-12-05 10:33:01\x1b[0m INFO vllm_router_rs::server: WARNING 12-05 05:33:06 [x.py:1] router line\n",
    "(EngineCore_DP0 pid=1) INFO 12-05 05:33:17 [core.py:158] Initializing ... enable_prefix_caching=True, "
    "compilation_config={'mode': <CompilationMode.NONE: 0>, 'cudagraph_mode': <CUDAGraphMode.FULL_AND_PIECEWISE: (2, 1)>, "
    "'prefill_cudagraph_capture_token_sizes': [1, 2, 1024], 'decoder_replay_cudagraph_capture_sizes': [], }\n",
    "(Worker_DP0_EP0 pid=2) WARNING 12-05 05:37:13 [utils.py:467] lm_head guard engaged at n=5\n",
    "(Worker_DP1_EP1 pid=3) WARNING 12-05 05:37:16 [utils.py:467] lm_head guard engaged at n=2\n",
    "(Worker_DP0_EP0 pid=2) INFO 12-05 05:35:37 [utils.py:417]   attention |    40 | ROCM_FLASHMLA_SPARSE_DSV41 | "
    "language_model.model.layers.[0-39].attn\n",
    "(Worker_DP0_EP0 pid=2) WARNING 12-05 05:38:32 [jit_monitor.py:143] Triton kernel JIT compilation during "
    "inference: _sparse_mla_fp8. This causes a latency spike\n",
]


def test_startup_keeps_last_capture_and_stops_at_first_batch_line() -> None:
    rows = {r["key"] + ("" if r["key"] != "warning" else ":" + r["value"]): r
            for r in batch_log.startup_findings(TS_STARTUP, "tokenspeed")}
    assert rows["decode_graph_batches"] == {"key": "decode_graph_batches", "value": "3, 2, 1", "line": 4, "count": 2}
    assert rows["prefill_decoder_buckets"]["value"] == "1, 2, 8192"
    assert rows["allreduce"]["value"] == "unavailable" and rows["parallel_attention"]["line"] == 1
    assert rows["in_flight_depth"]["value"] == "1"
    assert rows["warning:Synthetic acceptance length N enabled"]["line"] == 7
    assert not any("after the first batch line" in k for k in rows)


def test_startup_vllm_skips_router_lines_and_counts_warnings_over_ranks() -> None:
    rows = batch_log.startup_findings(VLLM_STARTUP, "vllm")
    got = {(r["key"], r["value"]): (r["line"], r["count"]) for r in rows}
    assert got[("compilation_mode", "NONE")] == (2, 1)
    assert got[("cudagraph_mode", "FULL_AND_PIECEWISE")] == (2, 1)
    assert got[("prefill_cudagraph_capture_token_sizes", "1, 2, 1024")] == (2, 1)
    assert got[("decoder_replay_cudagraph_capture_sizes", "[]")] == (2, 1)
    assert got[("enable_prefix_caching", "True")] == (2, 1)
    assert got[("warning", "lm_head guard engaged at n=N")] == (3, 2)
    assert got[("backend", "attention |    40 | ROCM_FLASHMLA_SPARSE_DSV41 | language_model.model.layers.[0-39].attn")] \
        == (5, 1)
    jit = "Triton kernel JIT compilation during inference: _sparse_mla_fp8. This causes a latency spike"
    assert got[("warning", jit)] == (6, 1)
    assert not any("router line" in v for _, v in got)
    with tempfile.TemporaryDirectory() as tdir:
        log = Path(tdir) / "server.stdout.log"
        log.write_text("".join(VLLM_STARTUP))
        out = subprocess.run([sys.executable, str(HERE / "batch_log.py"), "startup", str(log), "--engine", "vllm",
                              "--json"], capture_output=True, text=True, check=True).stdout
        assert json.loads(out)["findings"][0]["key"] == "compilation_mode"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)


def _band_records(gaps_by_request, osl_extra=0):
    """AIPerf chunk records (aiperf_chunk_records' fields) whose ITL is the chunk gaps' sum over OSL - 1, one chunk of
    3.5 tokens a gap (OSL - 1 = 3.5 x chunks, rounded) and ISL 1,000 x the request's index."""
    out = []
    for i, gaps in enumerate(gaps_by_request):
        tok = round(3.5 * len(gaps)) + osl_extra
        out.append({"start": 0.0, "end": 1.0, "ttft_s": 0.5, "osl": tok + 1, "itl_ms": sum(gaps) / tok,
                    "icl_ms": list(gaps), "isl": 1000 * (i + 1)})
    return out


def test_itl_band_splits_each_request_and_its_terms_rebuild_the_mean_itl() -> None:
    """itl_band (ITL_BAND_RULE): 20 requests of 10 gaps of 20 ms and 0 to 3 long gaps of 300 ms (in place of short
    ones): per request S + L is its ITL (tail 0), the terms rebuild the mean gap ITL exactly, and the q0.85-q0.95 band
    holds the requests with the most long gaps."""
    reqs = [[20.0] * (10 - (i % 4)) + [300.0] * (i % 4) for i in range(20)]
    b = batch_log.itl_band(_band_records(reqs), long_gap_ms=60.0, lo=0.85, hi=0.95)
    a = b["all"]
    assert a["requests"] == 20 and abs(a["tail_ms_per_token"]) < 1e-12
    t = a["terms"]
    rebuilt = ((1 - t["s"]) * t["short_gap_ms"] + t["s"] * t["long_gap_ms"]) / t["tokens_per_chunk"]
    assert abs(rebuilt - a["gap_itl_mean_ms"]) < 1e-9 and abs(a["gap_itl_mean_ms"] - a["itl_mean_ms"]) < 1e-9
    assert abs(t["short_gap_ms"] - 20.0) < 1e-9 and abs(t["long_gap_ms"] - 300.0) < 1e-9
    assert a["long_gaps_a_request"] == {"0": 0.25, "1": 0.25, "2": 0.25, "3+": 0.25}
    # ITL values: 4 distinct levels (0..3 long gaps), the band between q0.85 and q0.95 holds the 3-long-gap level
    assert b["band"]["requests"] == 5 and b["band"]["long_gaps_a_request"]["3+"] == 1.0
    assert abs(b["itl_p90_ms"] - batch_log.percentile([r["itl_ms"] for r in _band_records(reqs)], .9)) < 1e-12
    assert b["band"]["osl_bins"][0]["requests"] == 5 and b["all"]["isl"]["mean"] == 10500.0
    assert "| band | 5 |" in batch_log.render_itl_band(b, "x")


def test_band_split_sums_to_the_p90_difference_and_splits_its_lengths_by_the_step_split() -> None:
    """band_split (BAND_SPLIT_RULE): this run's long gaps are more frequent and its short gaps longer than the
    reference's; the six terms add up to the ITL p90 difference exactly; length_parts splits the short-gap term as a
    step split's decode-only pass difference (4 ms at equal work, 2 ms of load) at this band's s and k."""
    this = batch_log.itl_band(_band_records([[25.0] * (10 - (i % 4)) + [300.0] * (i % 4) for i in range(20)]), 60.0)
    ref = batch_log.itl_band(_band_records([[16.0] * (10 - (i % 2)) + [350.0] * (i % 2) for i in range(20)]), 60.0)
    bs = batch_log.band_split(this, ref, "v")
    assert abs(bs["sum_of_terms_ms"] - bs["difference_ms"]) < 1e-9
    assert [t["term"] for t in bs["terms"]] == ["short_gap_length", "long_gap_length", "long_gap_share",
                                                "tokens_per_chunk", "tail", "band_offset"]
    short = bs["terms"][0]
    assert abs(short["ms"] - (1 - bs["this_s"]) * (25.0 - 16.0) / bs["this_k"]) < 1e-9
    ss = {"model": "max", "terms": [{"term": "decode_only_length", "equal_work_ms_a_pass": 4.0, "work_ms_a_pass": 2.0},
                                    {"term": "mix_length"}]}
    lp = batch_log.length_parts(bs, bs["this_s"], bs["this_k"], ss, "ms")
    assert lp["model"] == "max" and lp["long_gap_length"]["split"] == "no fit"
    x = lp["short_gap_length"]
    assert abs(x["equal_work"] - (1 - bs["this_s"]) * 4.0 / bs["this_k"]) < 1e-12
    # the band selection (BAND_SELECTION_RULE): the band's short gap over the hour's, this run's less the reference's
    sel = bs["selection"]["short_gap_length"]
    assert abs(sel[0] - (this["band"]["terms"]["short_gap_ms"] - this["all"]["terms"]["short_gap_ms"])) < 1e-12
    assert abs(x["band_selection"] - (1 - bs["this_s"]) * (sel[0] - sel[1]) / bs["this_k"]) < 1e-12
    assert abs(x["equal_work"] + x["work"] + x["band_selection"] + x["rest"] - short["ms"]) < 1e-12
    bs["length_parts"] = [lp]
    assert "| short_gap_length |" in batch_log.render_band_split(bs, "x")
    import pytest
    with pytest.raises(ValueError):
        batch_log.band_split(this, dict(ref, long_gap_ms=100.0), "v")


def test_step_split_max_model_reads_the_largest_ranks_fits_and_work() -> None:
    """--step-split-model max (STEP_SPLIT_MAX_RULE): the decode-only length splits by the fits on the largest rank's
    rows at the row-weighted largest-rank x of each engine (this 30 rows: 15 + 0.25 x; reference 22 rows: 10 + 0.25 x),
    the Mix length by the fits on the largest rank's prompt tokens; the rebuilt figures are the sum model's."""
    k = 3.5
    tl = {"reconciliation": {"acceptance": k, "decode_rows_summed": 10000.0,
                             "parts_ms_per_token": {"mix": 0.1 * 330.0 / k, "prefill-only": 0.0,
                                                    "decode-only": 0.9 * 22.5 / k},
                             "rows_per_round": {"mix": 100.0}, "predicted_pooled_ms_per_token": (33.0 + 20.25) / k},
          "summary": {"kinds": {"mix": {"n": 10, "per_s": 1.4}},
                      "fits": {"decode_by_sum_rows": {"a": 15.0, "b": 0.03}, "extend_by_sum_tokens": {"a": 140.0, "b": 0.0027},
                               "decode_by_max_rows": {"a": 15.0, "b": 0.25, "r2": 0.6},
                               "extend_by_max_tokens": {"a": 55.0, "b": 0.0128, "r2": 0.85}},
                      "carried": {"decode-only": {"decode_rows_sum": {"mean": 220.0}, "decode_rows_max_rank": {"mean": 29.0},
                                                  "decode_rows_max_row_weighted": 30.0},
                                  "mix": {"prompt_tokens_sum": {"mean": 70000.0}, "prompt_tokens_max_rank": {"mean": 21000.0},
                                          "prompt_tokens_max_row_weighted": 21484.375}},
                      "cadence": {"decode_only_between": {"mean": 16.0}, "seconds_between": {"mean": 0.7}}}}
    vs = {"dp_steps": {"row_weighted_dp_steps": {"prompt": {"row_share": 0.015, "ms": 380.0},
                                                 "decode_only": {"row_share": 0.985, "ms": 15.5},
                                                 "per_token": {"acceptance": k, "ms_per_token": (0.015 * 380 + 0.985 * 15.5) / k}},
                       "fits": {"decode_by_sum_rows": {"a": 11.0, "b": 0.037}, "prompt_by_sum_tokens": {"a": 187.0, "b": 0.00128},
                                "decode_by_max_rows": {"a": 10.0, "b": 0.25, "r2": 0.9},
                                "prompt_by_max_tokens": {"a": -13.0, "b": 0.0126, "r2": 0.77}},
                       "kinds": {"decode_only": {"steps": 90, "sum_decode_rows": {"mean": 137.0}, "max_decode_rows": {"mean": 23.0},
                                                 "max_decode_rows_row_weighted": 22.0},
                                 "prompt": {"steps": 10, "per_s": 0.75, "sum_prompt_tokens": {"mean": 149000.0},
                                            "max_prompt_tokens": {"mean": 30900.0}, "max_prompt_tokens_row_weighted": 31000.0}}},
          "ranks": {}}
    ss = batch_log.step_split(tl, vs, "v", model="max")
    d = {t["term"]: t for t in ss["terms"]}
    assert ss["model"] == "max" and ss["x"] == "row-weighted" and ss["fits_r2"]["ref_decode"] == 0.9
    assert abs(d["decode_only_length"]["equal_work_ms_a_pass"] - 5.0) < 1e-9          # 20.5 - 15.5 at 22 rows
    assert abs(d["decode_only_length"]["work_ms_a_pass"] - 0.25 * 8.0) < 1e-9          # 30 - 22 rows at 0.25
    assert abs(d["mix_length"]["equal_work_ms_a_pass"] - (55.0 + 0.0128 * 31000 - (-13.0 + 0.0126 * 31000))) < 1e-9
    sum_ss = batch_log.step_split(tl, vs, "v")
    assert abs(sum_ss["difference_ms"] - ss["difference_ms"]) < 1e-12
    assert "fits on the largest rank work" in batch_log.render_step_split(ss, "x")
    import pytest
    with pytest.raises(ValueError):
        batch_log.step_split(tl, vs, "v", model="median")
    assert batch_log._row_weighted_max([(10.0, 2.0, 1.0), (30.0, 4.0, 3.0)]) == {
        "prompt_tokens_max_row_weighted": 25.0, "decode_rows_max_row_weighted": 3.5}


def test_itl_budget_band_and_decode_fit_bound_on_the_cli() -> None:
    """itl-budget LOG --timeline --decode-fit-max-ms 50 leaves the fixture's 100 ms decode-only passes out of the
    decode-only fits (the Mix fits keep theirs); --aiperf --band writes itl_band; --band without --aiperf is refused."""
    with tempfile.TemporaryDirectory() as d:
        log, export, t = _itl_budget_fixture(Path(d))
        start = datetime.datetime.fromtimestamp(t[0] - 1, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        end = datetime.datetime.fromtimestamp(t[-1] + 1, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        cmd = [sys.executable, str(HERE / "batch_log.py"), "itl-budget", str(log), "--window", f"{start},{end}",
               "--aiperf", str(export), "--timeline", "--decode-fit-max-ms", "50", "--band", "0.0,1.0", "--json"]
        out = json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout)
        summ = out["timeline"]["summary"]
        assert summ["decode_fit_max_ms"] == 50.0 and summ["fits"]["decode_by_sum_rows"]["n"] == 0
        assert summ["fits"]["extend_by_sum_tokens"]["n"] == 3
        assert out["itl_band"]["all"]["requests"] == 1 and out["itl_band"]["band"]["requests"] == 1
        bad = subprocess.run([sys.executable, str(HERE / "batch_log.py"), "itl-budget", str(log), "--window",
                              f"{start},{end}", "--band", "0.85,0.95"], capture_output=True, text=True)
        assert bad.returncode == 2 and "--band needs --aiperf" in bad.stderr


def test_closed_loop_predict_holds_or_follows_the_extend_pass() -> None:
    """closed_loop_predict (CLOSED_LOOP_PREDICT_RULE) by hand: 16 decode-only passes of 20 ms between extend passes of
    300 ms (fit 60 + 0.016 x Tmax, Tmax 15,000 of 60,000 over 8 ranks: phi 2, beta 0.004 ms a token), prompt tokens at
    100 a ms (beta x rho 0.4). A decode-only pass 5 ms shorter: (A) the cycle 16 x 15 + 300 = 540 ms against 620; (B)
    (16 x 15 + 60) / 0.6 = 500 ms against the model's 380 / 0.6; the band's p90 and the cycle's throughput follow;
    resolve_predict_ref reads d, the extend fit, phi and the interval from a vLLM reference."""
    tl = {"summary": {"ranks": list(range(8)),
                      "kinds": {"decode-only": {"mean": 20.0, "n": 1600, "s": 32.0}, "mix": {"n": 100, "s": 30.0},
                                "prefill-only": {"n": 0, "s": 0.0}},
                      "carried_view": {"extend": {"tokens_plain_mean": 60000.0, "tokens_max_rank_plain_mean": 15000.0,
                                                  "prompt_tokens_per_s": 100000.0}},
                      "cadence": {"decode_only_between": {"mean": 16.0}},
                      "fits": {"extend_by_max_tokens": {"a": 60.0, "b": 0.016}}},
          "reconciliation": {"acceptance": 3.5, "measured_pooled_ms_per_token": 10.0}}
    band = {"itl_p90_ms": 12.0, "band": {"terms": {"s": 0.05, "short_gap_ms": 21.0, "long_gap_ms": 400.0,
                                                   "tokens_per_chunk": 3.5}}}
    cp = batch_log.closed_loop_predict(tl, {"d": -5.0}, band, (1.0, 10.0, 19.0))
    A, B = cp["predictions"]["A"], cp["predictions"]["B"]
    assert abs(cp["baseline"]["phi"] - 2.0) < 1e-12 and abs(cp["baseline"]["beta_rho"] - 0.4) < 1e-12
    assert abs(A["I_ms"] - 540.0) < 1e-9 and abs(A["itl_ratio"] - 540.0 / 620.0) < 1e-12
    assert abs(B["I_ms"] - 500.0) < 1e-9 and abs(B["itl_ratio"] - 500.0 / (380.0 / 0.6)) < 1e-12
    assert abs(B["M_ms"] - 260.0) < 1e-9 and abs(B["T"] - 50000.0) < 1e-6
    assert abs(A["pooled_itl_ms"] - 10.0 * 540.0 / 620.0) < 1e-12
    assert abs(A["itl_p90_ms"] - (12.0 - (0.95 * 21.0 * 0.25) / 3.5)) < 1e-9
    assert abs(A["throughput_ratio"] - 30.0 / (20.0 + 10.0 * 540.0 / 620.0)) < 1e-12
    base = batch_log.closed_loop_predict(tl, {"d": 0.0})["predictions"]
    assert abs(base["A"]["itl_ratio"] - 1.0) < 1e-12 and abs(base["B"]["itl_ratio"] - 1.0) < 1e-12
    hold = batch_log.closed_loop_predict(tl, {"interval_s": 1.0}, budget=20000)["predictions"]["B"]
    assert abs(hold["M_ms"] - 460.0) < 1e-9 and abs(hold["N"] - 27.0) < 1e-9 and hold["over_budget"] is True  # Tmax 25,000
    ref = {"dp_steps": {"kinds": {"prompt": {"max_prompt_tokens": {"mean": 30000.0}, "sum_prompt_tokens": {"mean": 150000.0},
                                             "per_s": 0.75}},
                        "fits": {"prompt_by_max_tokens": {"a": -10.0, "b": 0.0125}}, "engines": {str(i): {} for i in range(8)}},
           "ranks": {str(i): {} for i in range(8)}}
    sx = {"terms": [{"term": "decode_only_length", "equal_work_at_this_x_ms_a_pass": 4.0}]}
    spec = batch_log.resolve_predict_ref({"d": "ref", "mix": "ref", "phi": "ref", "interval_s": "ref"}, tl, ref, sx)
    assert spec["d"] == -4.0 and spec["a"] == -70.0 and spec["b"] == 0.0125 and abs(spec["phi"] - 1.6) < 1e-12
    assert abs(spec["interval_s"] - 1 / 0.75) < 1e-12 and spec["resolved_from"] == ["d", "interval_s", "mix", "phi"]
    assert "| B |" in batch_log.render_closed_loop_predict(batch_log.closed_loop_predict(tl, spec), "x")


def test_carried_view_decode_fit_bound_leaves_host_gaps_out_of_the_balance() -> None:
    """carried_view(decode_fit_max_ms=60): a 500 ms decode-only pass (a host gap) is out of the balance's passes and
    fits, which then are exact (10 + 0.5 x Rmax); without the bound it is in and bends the fit."""
    passes = [{"kind": "decode-only", "ms": 10.0 + 0.5 * m, "t0": float(i), "T": 0, "Tmax": 0, "R": 4 * m, "Rmax": m + 2,
               "n": 4} for i, m in enumerate((8, 10, 12, 14))]
    passes = [dict(p, ms=10.0 + 0.5 * p["Rmax"]) for p in passes]
    passes.append({"kind": "decode-only", "ms": 500.0, "t0": 9.0, "T": 0, "Tmax": 0, "R": 40, "Rmax": 12, "n": 4})
    passes.append({"kind": "extend", "ms": 300.0, "t0": 10.0, "T": 8000, "Tmax": 4000, "R": 40, "Rmax": 12, "n": 4})
    b = batch_log.carried_view(passes, 20.0, fit_max_ms=3000.0, decode_fit_max_ms=60.0)["balance"]
    assert b["passes"] == 4 and abs(b["fit_by_max_rows"]["b"] - 0.5) < 1e-12 and abs(b["fit_by_max_rows"]["r2"] - 1) < 1e-12
    assert batch_log.carried_view(passes, 20.0, fit_max_ms=3000.0)["balance"]["passes"] == 5


PETIT_SLOT_BYTES = 20889600


def _rebalance_fixture():
    """Two rebalances on two ranks, 4 layers in chunks of 2 (log_fixtures.rebalance_log): rebalance 1's snapshot in round
    101 (+5 ms), commit in 120 (+2 ms), chunks in 121 (+30 ms) and 122 (+20 ms); rebalance 2 the same 1000 forwards
    later at rounds 250/251/270 with chunks of +40 and +10 ms."""
    stalls = {101: 5.0, 120: 2.0, 121: 30.0, 122: 20.0, 251: 0.0, 270: 0.0, 271: 40.0, 272: 10.0}
    return log_fixtures.rebalance_log(T, rebalances=((100, 101, 120, 1000), (250, 251, 270, 2000)), stalls=stalls)


def _in_utc(fn):
    old = os.environ.get("TZ")
    os.environ["TZ"] = "UTC"
    import time
    time.tzset()
    try:
        return fn()
    finally:
        if old is None:
            os.environ.pop("TZ", None)
        else:
            os.environ["TZ"] = old
        time.tzset()


def test_rebalance_lines_parse_from_mains_format_strings() -> None:
    """Every line kind of main's live rebalancing (Rust controller and Python updater) parses with its fields; a batch
    line and an unrelated line are not rebalance lines."""
    lines = _in_utc(_rebalance_fixture)
    events = _in_utc(lambda: batch_log.rebalance_events(lines))
    kinds = __import__("collections").Counter(e["event"] for e in events)
    assert kinds == {"staging": 2, "window": 4, "snapshot": 4, "commit": 4, "applied": 4, "layer": 12}
    w = batch_log.parse_rebalance_line(log_fixtures.eplb_window(T, 1000, 900))
    assert w == {"ts": T, "event": "window", "forward": 1000, "sampled_forwards": 900}
    # the fmt layer's ANSI field names are stripped
    ansi = (f"[ts] \x1b[2m{ts(T)}\x1b[0m \x1b[32m INFO\x1b[0m \x1b[2mts_control::eplb\x1b[0m\x1b[2m:\x1b[0m EPLB recording "
            "window closed \x1b[3mforward\x1b[0m\x1b[2m=\x1b[0m7 \x1b[3msampled_forwards\x1b[0m\x1b[2m=\x1b[0m3")
    assert batch_log.parse_rebalance_line(ansi)["forward"] == 7
    c = batch_log.parse_rebalance_line(log_fixtures.eplb_commit(T, 52, 0.95, 0.99, model="draft"))
    assert c["model"] == "draft" and c["moved"] == 52 and c["min"] == 0.95 and c["mean"] == 0.99
    layer = _in_utc(lambda: batch_log.parse_rebalance_line(log_fixtures.eplb_layer(T, 39, 4, 3, 2, 1, "deadbeef")))
    assert layer == {"ts": T, "event": "layer", "layer": 39, "slots_in": 4, "slots_out": 3, "same_gpu": 2,
                     "free_riders": 1, "plan": "deadbeef"}
    st = _in_utc(lambda: batch_log.parse_rebalance_line(log_fixtures.eplb_staging(T, 1036.0, 8)))
    assert st["mib"] == 1036.0 and st["ep_ranks"] == 8
    assert batch_log.parse_rebalance_line(batch(T, "Decode", 0, running_req=3)) is None
    assert batch_log.parse_rebalance_line("[ts] x Expert parallel size 8") is None


def test_rebalance_table_groups_chunks_and_ties_each_op_to_its_round() -> None:
    """The fixture's two rebalances: window forwards and interval, observed and expected balancedness and inverses,
    moved slots (5 + 3 copies) and bytes, per chunk the slot counts and bytes of both ranks' lines, and the excess of
    the snapshot, commit and chunk rounds over the 50 ms of their neighbours, per rank and max; the cost is their sum."""
    res = _in_utc(lambda: batch_log.rebalance_table(_rebalance_fixture(), 2, PETIT_SLOT_BYTES))
    assert res["rounds"] == 400 and abs(res["median_round_ms"] - 50.0) < 1e-3 and len(res["staging"]) == 2
    one, two = res["rebalances"]
    assert one["k"] == 1 and two["k"] == 2 and one["window"]["forward"] == [1000] and one["window"]["copies"] == 2
    tgt = one["models"]["target"]
    assert tgt["snapshot"]["min"] == 0.64 and abs(tgt["snapshot"]["busiest_over_mean_worst"] - 1 / 0.64) < 1e-12
    assert abs(tgt["snapshot"]["busiest_over_mean_of_mean"] - 1 / 0.81) < 1e-12 and tgt["snapshot"]["agree"]
    assert tgt["commit"]["moved_per_copy"] == [3, 5] and tgt["commit"]["moved_slots"] == 8
    assert tgt["commit"]["moved_bytes"] == 8 * 20889600 and abs(tgt["commit"]["busiest_over_mean_worst"] - 1 / 0.95) < 1e-12
    assert (one["snapshot_round"], one["commit_round"], one["chunk_rounds"]) == (101, 120, [121, 122])
    assert one["chunk_rounds_match"] and two["chunk_rounds"] == [271, 272]
    c0, c1 = one["chunks"]
    assert c0["layers"] == [0, 1] and c0["lines"] == 3 and (c0["slots_in"], c0["slots_out"]) == (4, 5)
    assert (c0["same_gpu"], c0["free_riders"]) == (1, 1) and c0["bytes_received"] == 4 * 20889600
    assert c0["bytes_sent"] == 5 * 20889600 and c0["bytes_local"] == 2 * 20889600
    assert c1["layers"] == [2, 3] and c1["slots_in"] == 4
    for cost, want in ((c0["cost"], 30.0), (c1["cost"], 20.0), (one["snapshot_cost"], 5.0), (one["commit_cost"], 2.0)):
        assert abs(cost["max_excess_ms"] - want) < 1e-3 and abs(cost["max_excess_span_ms"] - want) < 1e-3
        assert sorted(cost["per_rank"]) == [0, 1] and all(abs(v["excess_ms"] - want) < 1e-3
                                                         for v in cost["per_rank"].values())
    assert abs(one["cost_ms"] - 57.0) < 1e-3 and abs(two["cost_ms"] - 50.0) < 1e-3
    # net of the overlap shift: the fixture's ops sit between decode rounds, so the blocks keep the same excess
    assert one["ops_after_prompt"] == 0 and len(one["net_costs"]) == 2
    assert abs(res["cost_ms"] - 107.0) < 1e-3 and res["host_gaps"]["factor"] == 2.0
    assert one["interval_forwards"] == 1000 and two["interval_forwards"] == 1000
    assert abs(two["cost_share"] - 50.0 / (1000 * 50.0)) < 1e-7
    md = batch_log.rebalance_markdown(res)
    assert "| 1 | target | 1000 | 1000 | 123456 | 0.640 / 0.810 | 1.5625 / 1.2346 | 8 (3,5) | 0.167 |" in md
    # a window keeps the rebalances whose commit falls inside
    t2 = two["models"]["target"]["commit"]["first"]
    kept = _in_utc(lambda: batch_log.rebalance_table(_rebalance_fixture(), 2, PETIT_SLOT_BYTES,
                                                     window=(t2 - 1, t2 + 1)))
    assert [r["k"] for r in kept["rebalances"]] == [2]
    # the totals: every rebalance without a window; the kept one, with the net cost's share of the window, with one
    total = res["totals"]
    assert (total["rebalances"], total["first_k"], total["last_k"]) == (2, 1, 2)
    assert total["moved_slots"] == 8 + two["models"]["target"]["commit"]["moved_slots"]
    assert abs(total["net_cost_ms"] - (one["net_cost_ms"] + two["net_cost_ms"])) < 1e-9
    assert total["window_ms"] is None and total["net_cost_share_of_window"] is None
    assert "Totals of the 2 kept rebalances (k 1 to 2)" in md
    kt = kept["totals"]
    assert kt["rebalances"] == 1 and abs(kt["window_ms"] - 2000.0) < 1e-6
    assert abs(kt["net_cost_share_of_window"] - kept["rebalances"][0]["net_cost_ms"] / 2000.0) < 1e-12
    assert "% of the 2.0 s window" in batch_log.rebalance_markdown(kept)


def test_rebalance_reads_the_min_balance_gain_hold_line() -> None:
    """--eplb-min-balance-gain (r2c-eplb-churn): EP rank 0's 'K of L layers keep their live rows' line parses, joins
    the rebalance it was planned in (before that rebalance's commit) and is listed after the first table; a log without
    it has hold None and no such line (the table as before)."""
    h = batch_log.parse_rebalance_line(log_fixtures.eplb_hold(T, 38, 40, 0.02))
    assert h == {"ts": T, "event": "hold", "model": "target", "kept": 38, "layers": 40, "min_gain": 0.02}
    assert batch_log.parse_rebalance_line(log_fixtures.eplb_hold(T, 40, 40, 0))["min_gain"] == 0.0
    lines = _in_utc(_rebalance_fixture)
    plain = _in_utc(lambda: batch_log.rebalance_table(lines, layers_per_chunk=2, slot_bytes=PETIT_SLOT_BYTES))
    assert all(m["hold"] is None for rb in plain["rebalances"] for m in rb["models"].values())
    assert "keep their live rows" not in batch_log.rebalance_markdown(plain)
    assert "kept their live rows" not in batch_log.rebalance_markdown(plain)
    # put the hold line right before each rebalance's first commit copy
    held, n = [], 0
    for line in lines:
        if "committed placement moves" in line and (not held or "committed placement moves" not in held[-1]):
            n += 1
            held.append(log_fixtures.eplb_hold(T, 40 - n, 40, 0.02))
        held.append(line)
    res = _in_utc(lambda: batch_log.rebalance_table(held, layers_per_chunk=2, slot_bytes=PETIT_SLOT_BYTES))
    one, two = res["rebalances"]
    assert one["models"]["target"]["hold"]["kept"] == 39 and two["models"]["target"]["hold"]["kept"] == 38
    assert one["models"]["target"]["hold"]["min_gain"] == 0.02 and one["models"]["target"]["hold"]["agree"]
    # every other field as without the line
    strip = lambda r: [{**rb, "models": {k: {**m, "hold": None} for k, m in rb["models"].items()}}  # noqa: E731
                       for rb in r["rebalances"]]
    assert strip(res) == strip(plain)
    md = batch_log.rebalance_markdown(res)
    assert ("Layers that kept their live rows (--eplb-min-balance-gain): rebalance 1 target 39 of 40 (G 0.02); "
            "rebalance 2 target 38 of 40 (G 0.02).") in md


def test_rebalance_block_cost_nets_out_the_prompt_forward_an_op_waits_for() -> None:
    """Decode rounds of 50 ms and a 32,768-token Mix round of 700 ms every 20th, timed at ROUND_LAG. An op of 30 ms
    right after the Mix of round 100 blocks behind that forward: round 99 reads 730 ms and the Mix 50 ms. Weighed
    round by round against its kind, the Mix's 650 ms land on the op; the block [99, 101] keeps only its 30 ms. A
    50-ms op after a decode round costs its 50 ms either way."""
    def line(kind):
        return {"kind": kind, "running": 8, "new_seq": 1 if kind == "Mix" else 0, "new_token": 32768 if kind == "Mix" else 0}
    rounds = []
    for i in range(300):
        kind = "Mix" if i % 20 == 0 else "Decode"
        rounds.append({"ts": float(i), "lines": {0: line(kind), 1: line("Decode" if kind == "Decode" else "Mix")},
                       "ms": 700.0 if kind == "Mix" else 50.0})
    rounds[99]["ms"], rounds[100]["ms"] = 730.0, 50.0
    rounds[150]["ms"] = 100.0
    exclude = {98, 99, 100, 101, 149, 150, 151}
    net = batch_log.rebalance_block_cost(rounds, 100, 100, exclude=exclude)
    assert net["rounds"] == [99, 101] and net["after_prompt"] == 1 and abs(net["ms"] - 830.0) < 1e-9
    assert all(abs(v["excess_ms"] - 30.0) < 1e-9 for v in net["per_rank"].values()) and net["max_excess_ms"] == 30.0
    decode = batch_log.rebalance_block_cost(rounds, 150, 150, exclude=exclude)
    assert decode["after_prompt"] == 0 and abs(decode["max_excess_ms"] - 50.0) < 1e-9
    assert batch_log.rebalance_block_cost(rounds, 0, 0) is None  # no round before the block


def test_rebalance_cost_lines_the_updater_writes_parse() -> None:
    """fixtures/eplb-cost: three lines TokenSpeed's updater wrote (r2-eplb-dev2's series, its CPU test of one chunk of
    two layers with the step kinds apart): the snapshot's routes and split, the chunk's slots, bytes and milliseconds
    (no device events off a GPU), and the balance line's six series."""
    lines = (HERE / "fixtures" / "eplb-cost" / "tokenspeed-updater-lines.log").read_text().splitlines(True)
    snap, chunk, bal = (batch_log.parse_rebalance_line(line) for line in lines)
    assert snap["event"] == "snapshot_cost" and (snap["k"], snap["model"], snap["rank"], snap["routes"]) == (
        1, "target", 0, 360)
    assert snap["split"] == {"decode": 200, "prefill": 160} and snap["reduce_ms"] is None
    assert snap["ts"] is not None
    assert chunk["event"] == "chunk_cost" and chunk["layers"] == [0, 1] and chunk["chunk"] == 1
    assert (chunk["received"], chunk["sent"], chunk["same_gpu"], chunk["free_riders"]) == (1, 1, 2, 0)
    assert (chunk["bytes_written"], chunk["bytes_sent"], chunk["slot_bytes"]) == (108, 36, 36)
    assert chunk["host_ms"] == 12.5 and chunk["device_ms"] is None
    assert chunk["ts"] == datetime.datetime(2026, 12, 24, 3, 0, 0, 1, tzinfo=datetime.timezone.utc).timestamp()
    assert bal["event"] == "chunk_balance" and not bal["rank_local"]
    assert bal["series"] == {"observed total": [1.1111, 1.1111], "expected total": [1.3333, 1.1111],
                             "observed decode": [1.6, 1.6], "expected decode": [1.0, 1.6],
                             "observed prefill": [2.0, 2.0], "expected prefill": [1.75, 2.0]}
    # main's own lines are not cost lines
    assert batch_log.parse_rebalance_cost_line(log_fixtures.eplb_layer(T, 3, 1, 1, 0, 0)) is None
    assert batch_log.parse_rebalance_cost_line(log_fixtures.eplb_applied(T, 2)) is None


def test_rebalance_of_the_updaters_lines_alone_takes_their_k_and_a_negative_offset(tmp_path) -> None:
    """fixtures/eplb-cost holds the updater's lines of rebalance 1 and no controller line: the rebalance takes k 1 from
    them (k_from logged; it printed `| None | target | 1 | ...` and "k": null, r2c-eplb-prep), and `--log-utc-offset
    -05:00` given apart (exit 2 before) reads as `--log-utc-offset=-05:00`."""
    log = HERE / "fixtures" / "eplb-cost" / "tokenspeed-updater-lines.log"
    base = [sys.executable, str(HERE / "batch_log.py"), "rebalance", str(log), "--slot-bytes", str(PETIT_SLOT_BYTES)]
    out = {}
    for words in (["--log-utc-offset", "-05:00"], ["--log-utc-offset=-05:00"]):
        done = subprocess.run([*base, "--json", *words],
                              capture_output=True, text=True)
        assert done.returncode == 0, done.stderr
        out[len(words)] = json.loads(done.stdout)
    assert out[1] == out[2]
    (rb,) = out[2]["rebalances"]
    assert (rb["k"], rb["k_from"], rb["applied"]["copies"]) == (1, "logged", 0)
    assert rb["logged"]["target"]["chunks"][0]["host_ms_max"] == 12.5
    md = subprocess.run([*base, "--log-utc-offset", "-05:00"],
                        capture_output=True, text=True, check=True).stdout
    assert "| 1 | target | 1 | 0,1 | 1 | 1 | 1 | 2 | 0 |" in md and "| None |" not in md
    # a group whose cost lines name two k, or a rebalance closed by its 'applied' lines, keeps the applied count
    lines = log.read_text().splitlines(True)
    two = lines + [lines[1].replace("Expert rebalance 1 ", "Expert rebalance 2 ")]
    (mixed,) = batch_log.group_rebalances(batch_log.rebalance_events(two))[1]
    assert mixed["k"] is None and "k_from" not in mixed
    closed = _in_utc(lambda: batch_log.rebalance_table(_rebalance_fixture(), 2, PETIT_SLOT_BYTES))
    assert [r["k"] for r in closed["rebalances"]] == [1, 2] and all("k_from" not in r for r in closed["rebalances"])
    assert batch_log.join_utc_offset(["x", "--log-utc-offset", "-05:00", "--log-utc-offset", "+01:00", "-v"]) == [
        "x", "--log-utc-offset=-05:00", "--log-utc-offset", "+01:00", "-v"]
    assert batch_log.join_utc_offset(["--log-utc-offset", "--json"]) == ["--log-utc-offset", "--json"]


def test_rebalance_table_reads_the_logged_cost_beside_the_round_excess() -> None:
    """The fixture with the updater's cost lines (log_fixtures.rebalance_log cost_lines): per rebalance and chunk the
    ranks' slots and bytes as logged, the slowest rank's host (stall + 1) and device (stall) milliseconds, the
    snapshot's all-reduce, and per series each layer's busiest/mean; the round-excess cost is unchanged."""
    stalls = {101: 5.0, 120: 2.0, 121: 30.0, 122: 20.0, 251: 0.0, 270: 0.0, 271: 40.0, 272: 10.0}
    lines = _in_utc(lambda: log_fixtures.rebalance_log(T, rebalances=((100, 101, 120, 1000), (250, 251, 270, 2000)),
                                                       stalls=stalls, cost_lines=True))
    kinds = __import__("collections").Counter(e["event"] for e in _in_utc(lambda: batch_log.rebalance_events(lines)))
    assert (kinds["snapshot_cost"], kinds["chunk_cost"], kinds["chunk_balance"]) == (4, 8, 4)
    res = _in_utc(lambda: batch_log.rebalance_table(lines, layers_per_chunk=2, slot_bytes=PETIT_SLOT_BYTES))
    one, two = res["rebalances"]
    assert abs(one["cost_ms"] - 57.0) < 1e-3 and abs(two["cost_ms"] - 50.0) < 1e-3
    logged = one["logged"]["target"]
    assert logged["snapshot"]["routes"] == {0: 1000, 1: 2000} and logged["snapshot"]["reduce_ms_max"] == 2.0
    assert logged["snapshot"]["split"][1] == {"decode": 1200, "prefill": 800}
    c0, c1 = logged["chunks"]
    assert c0["layers"] == [0, 1] and c0["ranks"] == 2 and (c0["received"], c0["sent"]) == (4, 5)
    assert (c0["same_gpu"], c0["free_riders"], c0["most_received"]) == (1, 1, 3)
    assert c0["bytes_written"] == 6 * 1000000 and c0["bytes_sent"] == 5 * 1000000
    assert (c0["host_ms_max"], c0["device_ms_max"]) == (31.0, 30.0) and (c1["host_ms_max"], c1["device_ms_max"]) == (
        21.0, 20.0)
    assert logged["host_ms_sum_of_max"] == 52.0 and logged["bytes_written"] == c0["bytes_written"] + c1["bytes_written"]
    assert logged["balance_by_layer"]["observed total"] == {0: 1.5, 1: 1.6, 2: 1.7, 3: 1.8}
    assert abs(logged["balance"]["observed decode"]["mean"] - 1.65) < 1e-9
    assert logged["balance"]["expected total"]["max"] == 1.01
    assert two["logged"]["target"]["chunks"][0]["host_ms_max"] == 41.0
    md = batch_log.rebalance_markdown(res)
    assert "| 1 | target | 1 | 0,1 | 2 | 4 | 5 | 1 | 1 | 0.006 | 0.005 | 3 | 31.0 | 30.0 | decode 1.5500 -> 1.0100, " \
           "total 1.5500 -> 1.0100 |" in md
    assert "| 1 | target | observed total | 1.6500 | 1.8000 | 4 |" in md
    # Without cost lines (main's updater) the logged block is empty and no table is printed.
    plain = _in_utc(lambda: batch_log.rebalance_table(_rebalance_fixture(), 2, PETIT_SLOT_BYTES))
    assert plain["rebalances"][0]["logged"] == {}
    assert "busiest rank received" not in batch_log.rebalance_markdown(plain)


def test_rebalance_requires_slot_bytes_for_estimates() -> None:
    import pytest
    log = HERE / "fixtures" / "eplb-cost" / "tokenspeed-updater-lines.log"
    missing = subprocess.run([sys.executable, str(HERE / "batch_log.py"), "rebalance", str(log)],
                             capture_output=True, text=True)
    assert missing.returncode == 2 and "required: --slot-bytes" in missing.stderr
    with pytest.raises(ValueError, match="slot_bytes"):
        batch_log.rebalance_table(_rebalance_fixture())
    commit = {"moved_slots": 2}
    rows = [{"k": 1, "models": {"draft": {"commit": commit}}}]
    with pytest.raises(ValueError, match="slot_bytes"):
        batch_log.rebalance_totals(rows)
    assert batch_log.rebalance_totals(rows, slot_bytes=PETIT_SLOT_BYTES)["moved_gb"] == 41779200 / 1e9
    commit["moved_bytes"] = None
    assert batch_log.rebalance_totals(rows)["moved_gb"] is None
    commit["moved_bytes"] = 12
    assert batch_log.rebalance_totals(rows)["moved_gb"] == 12 / 1e9


def test_rebalance_slot_bytes_by_model_and_historical_fallback() -> None:
    f = log_fixtures
    lines = [f.eplb_commit(T, 4, .9, .95), f.eplb_commit(T, 3, .9, .95, "draft"),
             f.eplb_layer(T, 0, 3, 2, 1, 0), f.eplb_layer(T, 0, 2, 3, 0, 1)]
    costs = [f.eplb_cost_chunk(T, 1, 1, [0], 0, 3, 2, 1, 0, 10000000, 15, 7),
             f.eplb_cost_chunk(T, 1, 1, [0], 0, 2, 3, 0, 1, 4000000, 12, 3, "draft")]
    for records, target, draft, received, sent, local in (
            (costs, 40000000, 12000000, 38000000, 32000000, 14000000),
            ([], 28000000, 21000000, 35000000, 35000000, 14000000)):
        table = batch_log.rebalance_table(lines + records + [f.eplb_applied(T, 1)], slot_bytes=7000000)
        rb, = table["rebalances"]
        assert rb["models"]["target"]["commit"]["moved_bytes"] == target
        assert rb["models"]["draft"]["commit"]["moved_bytes"] == draft
        assert table["totals"]["moved_gb"] == target / 1e9
        chunk, = rb["chunks"]
        assert (chunk["bytes_received"], chunk["bytes_sent"], chunk["bytes_local"]) == (received, sent, local)
        assert received + local == target + draft
    assert "| 0.038 | 0.032 | 0.014 |" in batch_log.rebalance_markdown(
        batch_log.rebalance_table(lines + costs + [f.eplb_applied(T, 1)], slot_bytes=PETIT_SLOT_BYTES))


def test_rebalance_slot_bytes_per_update_and_layer_range() -> None:
    f = log_fixtures
    lines = [f.eplb_commit(T, 5, .9, .95), f.eplb_commit(T, 1, .9, .95, "draft"),
             f.eplb_layer(T, 0, 3, 3, 0, 0), f.eplb_layer(T, 2, 3, 3, 0, 0),
             f.eplb_cost_chunk(T, 1, 1, [0], 0, 2, 2, 0, 0, 10, 1),
             f.eplb_cost_chunk(T, 1, 2, [2], 0, 3, 3, 0, 0, 10, 1),
             f.eplb_cost_chunk(T, 1, 1, [0], 0, 1, 1, 0, 0, 5, 1, model="draft"), f.eplb_applied(T, 1),
             f.eplb_commit(T + 1, 2, .9, .95), f.eplb_layer(T + 1, 0, 2, 2, 0, 0),
             f.eplb_cost_chunk(T + 1, 2, 1, [0], 0, 2, 2, 0, 0, 12, 1), f.eplb_applied(T + 1, 2)]
    table = batch_log.rebalance_table(lines, layers_per_chunk=2, slot_bytes=PETIT_SLOT_BYTES)
    assert [[c["bytes_received"] for c in r["chunks"]] for r in table["rebalances"]] == [[25, 30], [24]]
    assert table["totals"]["moved_gb"] == 74 / 1e9


def test_rebalance_slot_bytes_partial_and_conflicting_records() -> None:
    f = log_fixtures
    lines = [f.eplb_commit(T, 2, .9, .95), f.eplb_commit(T, 1, .9, .95, "draft"),
             f.eplb_layer(T, 0, 3, 3, 0, 0), f.eplb_cost_chunk(T, 1, 1, [0], 0, 1, 1, 0, 0, 5, 1, model="draft")]
    target = f.eplb_cost_chunk(T, 1, 1, [0], 0, 2, 2, 0, 0, 10, 1)
    for extra in ([], [target, f.eplb_cost_chunk(T, 1, 1, [0], 1, 1, 1, 0, 0, 8, 1)],
                  [target, target.replace("10 a slot", "8 a slot")], [target.replace("wrote 20", "wrote 19")],
                  [target.replace("rebalance 1", "rebalance 2")]):
        table = batch_log.rebalance_table(lines + extra + [f.eplb_applied(T, 1)], slot_bytes=PETIT_SLOT_BYTES)
        rb, = table["rebalances"]
        assert rb["models"]["target"]["commit"]["moved_bytes"] is None
        assert rb["models"]["draft"]["commit"]["moved_bytes"] == 5
        assert table["totals"]["moved_gb"] is None
        assert rb["chunks"][0]["bytes_received"] is None
        assert "2 moved slots (- GB" in batch_log.rebalance_markdown(table)
    # The model sizes are known, but the unnamed layer count cannot be split between them.
    table = batch_log.rebalance_table(lines + [target, f.eplb_layer(T, 0, 1, 1, 0, 0), f.eplb_applied(T, 1)],
                                      slot_bytes=PETIT_SLOT_BYTES)
    rb, = table["rebalances"]
    assert rb["models"]["target"]["commit"]["moved_bytes"] == 20
    assert rb["chunks"][0]["bytes_sent"] is None


def test_rebalance_cost_lines_after_another_ranks_applied_copy_stay_in_their_rebalance() -> None:
    """The ranks write their lines at their own pace: in r3-place's l2 log rank 1's 'applied' copy came before other
    ranks' cost lines of the same rebalance, and each such line closed the group, so `rebalance` summed "135
    rebalances" for 29, split a chunk's ranks over several logged rows and took a rebalance's interval from a group
    with no window (its share k times too small). Here rebalance 1's last chunk_cost and chunk_balance lines follow its
    first 'applied' copy: still two rebalances, each chunk one row of both ranks, the interval 1,000 forwards."""
    stalls = {101: 5.0, 120: 2.0, 121: 30.0, 122: 20.0, 251: 0.0, 270: 0.0, 271: 40.0, 272: 10.0}
    lines = _in_utc(lambda: log_fixtures.rebalance_log(T, rebalances=((100, 101, 120, 1000), (250, 251, 270, 2000)),
                                                       stalls=stalls, cost_lines=True))
    events = _in_utc(lambda: [batch_log.parse_rebalance_line(x) for x in lines])
    first_applied = next(i for i, e in enumerate(events) if e and e["event"] == "applied")
    late = [i for i, e in enumerate(events[:first_applied])
            if e and e["event"] in ("chunk_cost", "chunk_balance") and e["k"] == 1][-2:]
    assert len(late) == 2
    moved = ([x for i, x in enumerate(lines[:first_applied + 1]) if i not in late] + [lines[i] for i in late]
             + lines[first_applied + 1:])
    res = _in_utc(lambda: batch_log.rebalance_table(moved, layers_per_chunk=2, slot_bytes=PETIT_SLOT_BYTES))
    reference = _in_utc(lambda: batch_log.rebalance_table(lines, layers_per_chunk=2, slot_bytes=PETIT_SLOT_BYTES))
    assert [r["k"] for r in res["rebalances"]] == [1, 2]
    assert [c["ranks"] for r in res["rebalances"] for c in r["logged"]["target"]["chunks"]] == [2, 2, 2, 2]
    assert [r["interval_forwards"] for r in res["rebalances"]] == [1000, 1000]
    assert batch_log.rebalance_markdown(res) == batch_log.rebalance_markdown(reference)
    assert "Summed cost of 2 rebalances:" in batch_log.rebalance_markdown(res)


def test_rebalance_mode_cli_and_a_log_without_rebalances(tmp_path) -> None:
    log = tmp_path / "server.log"
    log.write_text("".join(_in_utc(_rebalance_fixture)))
    env = {**os.environ, "TZ": "UTC"}
    out = subprocess.run([sys.executable, str(HERE / "batch_log.py"), "rebalance", str(log), "--layers-per-chunk", "2",
                          "--slot-bytes", str(PETIT_SLOT_BYTES), "--json", "--log-utc-offset", "+00:00"],
                         capture_output=True, text=True, env=env, check=True)
    res = json.loads(out.stdout)
    assert [r["k"] for r in res["rebalances"]] == [1, 2] and res["slot_bytes"] == 20889600
    md = subprocess.run([sys.executable, str(HERE / "batch_log.py"), "rebalance", str(log), "--layers-per-chunk", "2",
                         "--slot-bytes", "1000000000", "--log-utc-offset", "+00:00"], capture_output=True, text=True,
                        env=env, check=True).stdout
    assert "| 1 | target |" in md and "| 8.000 |" in md
    plain = tmp_path / "plain.log"
    plain.write_text("".join(batch(T + i * 0.05, "Decode", 0, running_req=3) for i in range(10)))
    empty = batch_log.rebalance_table(plain.read_text().splitlines(True), slot_bytes=PETIT_SLOT_BYTES)
    assert empty["rebalances"] == [] and empty["rounds"] == 10
    bad = subprocess.run([sys.executable, str(HERE / "batch_log.py"), "rebalance", str(log),
                          "--slot-bytes", str(PETIT_SLOT_BYTES), "--span", "-1"], capture_output=True, text=True)
    assert bad.returncode == 2 and "--span >= 0" in bad.stderr


# books (BOOKS_RULE): the pieces add up to the measured gaps, equal work by fits and bins, the P90 model's identity,
# and carried_view's decode_bins


def _books_inputs():
    k, s, s_ref = 3.5, 0.06, 0.04
    ld, ld_ref, lm, lm_ref = 30.0, 20.0, 500.0, 400.0
    terms = [
        {"term": "decode_only_length", "this": ld, "ref": ld_ref, "ms_per_token": (1 - s) * (ld - ld_ref) / k,
         "fit_this": [10.0, 0.2], "fit_ref": [5.0, 0.2], "x_this": 80.0, "x_ref": 60.0, "equal_work_ms_a_pass": 5.0},
        {"term": "mix_length", "this": lm, "ref": lm_ref, "ms_per_token": s * (lm - lm_ref) / k,
         "fit_this": [100.0, 0.012], "fit_ref": [50.0, 0.011], "x_this": 30000.0, "x_ref": 32000.0,
         "equal_work_ms_a_pass": 60.0},
        {"term": "mix_row_share", "this": s, "ref": s_ref, "ms_per_token": (s - s_ref) * (lm_ref - ld_ref) / k},
        {"term": "acceptance", "this": k, "ref": k, "ms_per_token": 0.0}]
    this_rebuilt = ((1 - s) * ld + s * lm) / k
    ref_rebuilt = ((1 - s_ref) * ld_ref + s_ref * lm_ref) / k
    it = {"step_split_max": [{"terms": terms, "this_rebuilt_ms": this_rebuilt, "ref_rebuilt_ms": ref_rebuilt}],
          "step_split": [{"ref_outside_steps_share_mean": 0.001}],
          "timeline": {"summary": {"ranks": list(range(8)),
                                   "carried_view": {"rows": {"decode-only": {"row_weighted": 560.0}}},
                                   "carried": {"mix": {"prompt_tokens_sum_row_weighted": 200000.0}}},
                       "reconciliation": {"acceptance": k, "host_gap_excess_ms_per_token": 0.15}},
          "chunk_split": {"band_split": {
              "terms": [{"term": "short_gap_length", "ms": 1.0}, {"term": "long_gap_length", "ms": 2.0},
                        {"term": "long_gap_share", "ms": 1.5}, {"term": "tokens_per_chunk", "ms": 0.01},
                        {"term": "tail", "ms": 0.0}, {"term": "band_offset", "ms": 0.05}],
              "difference_ms": 4.56, "this_s": 0.058, "this_k": 3.48, "this_p90_ms": 20.0, "ref_p90_ms": 15.44,
              "length_parts": [{"model": "max", "short_gap_length": {"band_selection": 0.1},
                                "long_gap_length": {"band_selection": 0.3}}]}}}
    st = {"ranks": {str(r): {} for r in range(8)},
          "dp_steps": {"kinds": {"decode_only": {"sum_decode_rows_row_weighted": 400.0},
                                 "prompt": {"sum_prompt_tokens_row_weighted": 210000.0}}}}
    rt_this = {"throughput_terms": {"pooled_ms_per_token": this_rebuilt - 0.09}}
    rt_ref = {"throughput_terms": {"pooled_ms_per_token": ref_rebuilt + 0.03}}
    return it, st, rt_this, rt_ref


def test_books_pieces_add_up_to_the_measured_gaps() -> None:
    it, st, rt_this, rt_ref = _books_inputs()
    b = batch_log.books_pieces(it, st, rt_this, rt_ref)
    po, p9 = b["pooled"], b["p90"]
    gap = rt_this["throughput_terms"]["pooled_ms_per_token"] - rt_ref["throughput_terms"]["pooled_ms_per_token"]
    assert abs(sum(po["pieces"].values()) - gap) < 1e-12 and abs(po["measured_gap"] - gap) < 1e-12
    assert abs(sum(p9["pieces"].values()) - 4.56) < 1e-12
    d = b["per_pass"]["decode"]
    # x_bar this 560 / 8 = 70, ref 400 / 8 = 50, phi_ref 60 / 50 = 1.2: imbalance 0.2 (80 - 84), load 0.2 x 1.2 x 20
    assert abs(d["imbalance"] - (-0.8)) < 1e-12 and abs(d["load"] - 4.8) < 1e-12 and d["equal_work"] == 5.0
    w = (1 - 0.06) / 3.5
    assert abs(w * (d["equal_work"] + d["imbalance"] + d["load"] + d["rest"]) - d["term_ms_per_token"]) < 1e-12
    assert abs(po["pieces"]["a_decode_only_equal_work"] - w * 5.0) < 1e-12
    assert abs(po["pieces"]["e_host_gaps_and_outside"] - (0.15 - 0.001 * po["ref_rebuilt"])) < 1e-12
    assert abs(po["pieces"]["f_client_against_server"] - (-0.09 - 0.03)) < 1e-12
    wb = (1 - 0.058) / 3.48
    assert abs(p9["pieces"]["a_decode_only_equal_work"] - wb * 5.0) < 1e-12
    assert abs(p9["pieces"]["f_band_selection"] - 0.4) < 1e-12


def test_books_p90_model_is_the_band_identity_on_the_clients_own_pieces() -> None:
    pt = {"short_gap_length": 34.0, "long_gap_length": 580.0, "long_gap_share": 0.058, "tokens_per_chunk": 3.5}
    sb, ms, ml, kb, off = 0.06, 36.0, 620.0, 3.48, -0.02
    mean = ((1 - sb) * ms + sb * ml) / kb
    band = {"band": {"terms": {"s": sb, "short_gap_ms": ms, "long_gap_ms": ml, "tokens_per_chunk": kb},
                     "gap_itl_mean_ms": mean}, "itl_p90_ms": mean + off, "all": {"itl_mean_ms": 18.0}}
    rounds = {"seen": {"LD_ms": 34.0, "LM_ms": 580.0, "mix_row_share": 0.058}, "tokens_a_step": 3.5}
    m = batch_log.books_p90_model(rounds, band, pt, (band, pt))
    assert abs(m["p90_own_selection_ms"] - (mean + off)) < 1e-9 and abs(m["p90_own_selection_error"]) < 1e-12
    assert abs(m["p90_no_selection_ms"] - ((1 - 0.058) * 34.0 + 0.058 * 580.0) / 3.5) < 1e-12
    assert abs(m["own_selection"]["r_s"] - sb / 0.058) < 1e-12


def test_books_fit_se_and_bins() -> None:
    xs = [float(x) for x in range(1, 41)]
    ys = [2.0 + 0.5 * x + (0.3 if i % 2 else -0.3) for i, x in enumerate(xs)]
    f = batch_log._fit_resid(xs, ys)
    n, xm = len(xs), sum(xs) / len(xs)
    sxx = sum((x - xm) ** 2 for x in xs)
    want = f["rms"] * (1 / n + (10.0 - xm) ** 2 / sxx) ** 0.5
    assert abs(batch_log._fit_se(f, 10.0) - want) < 1e-9
    this = [{"lo": 0, "hi": 50, "passes": 40, "ms_p50": 12.0}, {"lo": 50, "hi": 100, "passes": 5, "ms_p50": 30.0}]
    ref = [{"lo": 0, "hi": 50, "passes": 100, "ms_p50": 10.0}, {"lo": 50, "hi": 100, "passes": 100, "ms_p50": 11.0},
           {"lo": 100, "hi": 150, "passes": 50, "ms_p50": 13.0}]
    b = batch_log._bins_equal_work(this, ref, 30)
    assert b["weighted_diff_ms"] == 2.0 and b["ref_passes_covered"] == 0.4 and len(b["bins"]) == 1


def test_books_even_bars_take_the_larger_spread_and_label_context_groups() -> None:
    """r1-books2: the even bar is the reference less twice the larger of the two engines' spreads; a context group
    gives a labelled alternative bar (never below TokenSpeed's own spread)"""
    scores = {"total": [{"basis": "hour against hour", "this_total": 490000.0}], "ref_total": 600000.0,
              "p90": {"this": 49.0, "ref": 75.0}}
    sp_by = {"ts": {"total tok/s/GPU": (0.002, "ts-hours"), "P90 interactivity tok/s/user": (0.0015, "ts-hours")},
             "vllm": {"total tok/s/GPU": (0.006, "v2"), "P90 interactivity tok/s/user": (0.02, "v2")}}
    spreads = [{"name": "v3", "engine": "context", "total tok/s/GPU": 0.005, "P90 interactivity tok/s/user": 0.014},
               {"name": "c512", "engine": "context", "total tok/s/GPU": 0.001, "P90 interactivity tok/s/user": 0.002}]
    ev = batch_log.books_even(scores, sp_by, spreads)["bars"]
    by = {(x["score"], x["basis"]): x for x in ev}
    v = by[("total", "verdict")]
    assert v["engine"] == "vllm" and abs(v["bar"] - 600000.0 * 0.988) < 1e-6 and abs(v["bar_over_ref"] - 0.988) < 1e-12
    assert abs(v["this"][0]["over_bar"] - 490000.0 / (600000.0 * 0.988)) < 1e-12 and v["this"][0]["met"] is False
    assert abs(by[("p90", "verdict")]["bar"] - 75.0 * 0.96) < 1e-9
    assert abs(by[("p90", "context: v3")]["bar"] - 75.0 * 0.972) < 1e-9
    c = by[("total", "context: c512")]  # TokenSpeed's 0.2 % is larger than the group's 0.1 %
    assert c["engine"] == "ts" and abs(c["bar"] - 600000.0 * 0.996) < 1e-6


# The reference's spreads at C=1024 (request_times.py --group over r1-vllm-hour's h1 and h2 and r1-vllm-hours' kept
# hour vP; r2-tk-house2) and TokenSpeed's (r5-hours-h1/h2), as books.sh's --spread groups name them
EVEN_SPREADS = [
    {"name": "ts-hours", "engine": "ts", "labels": ["r5h1", "r5h2"], "total tok/s/GPU": 0.00198,
     "P90 interactivity tok/s/user": 0.00154, "pooled decode ms/token": 0.00201},
    {"name": "vllm-c1024-kept-h2", "engine": "vllm", "labels": ["vP", "vh2"], "total tok/s/GPU": 0.006214685628180434,
     "P90 interactivity tok/s/user": 0.01948654755426692, "pooled decode ms/token": 0.008751146588736923},
    {"name": "vllm-c1024-3h-h1-void", "engine": "context", "labels": ["vP", "vh1", "vh2"],
     "total tok/s/GPU": 0.005124402546745055, "P90 interactivity tok/s/user": 0.013840659208759995,
     "pooled decode ms/token": 0.006189025120526372}]
EVEN_READS = [{"label": "vh2", "total_tput_per_gpu": 611601.10902, "intvty_p90": 74.61123},
              {"label": "vh1", "total_tput_per_gpu": 611721.39882, "intvty_p90": 73.77809},
              {"label": "vP", "total_tput_per_gpu": 606249.3306, "intvty_p90": 72.58303}]


def test_even_bars_take_the_named_spread_group_and_reference_hour(tmp_path) -> None:
    """BOOKS_EVEN_RULE and rank's even (r2-h4 section 10): the reference's spread at C=1024 is its three admitted
    hours h1, h2 and the kept vP (0.512 % total, 1.384 % P90; r2-void) and the bar's reference hour h2 (the user,
    2026-12-26: 605,332.9 and 72.546). books.sh tags that group context and the kept pair (vP, h2: 0.621 %, 1.949 %)
    vllm, so the bars were the old 603,999.3 / 71.703; --even-spread vllm=GROUP and --even-ref LABEL make the group and
    the hour inputs, in books (its bars, spread_by_engine and render) and in rank (over the books' spread rows and
    reads, or the books' own choice by default); an unknown group or label is refused."""
    scores = {"total": [{"basis": "hour against hour", "this_total": 517975.23968}], "ref_total": 611601.10902,
              "p90": {"this": 53.12025, "ref": 74.61123}}
    h2 = {"label": "vh2", "total": 611601.10902, "p90": 74.61123}

    def verdict(ev):
        return {x["score"]: x for x in ev["bars"] if x["basis"] == "verdict"}
    old = verdict(batch_log.books_even(scores, batch_log.books_spread_by_engine(EVEN_SPREADS), EVEN_SPREADS))
    assert round(old["total"]["bar"], 1) == 603999.3 and round(old["p90"]["bar"], 3) == 71.703
    assert old["p90"]["group"] == "vllm-c1024-kept-h2" and old["p90"]["ref_label"] is None
    sp_by = batch_log.books_spread_by_engine(EVEN_SPREADS, {"vllm": "vllm-c1024-3h-h1-void"})
    assert sp_by["vllm"]["total tok/s/GPU"] == (0.005124402546745055, "vllm-c1024-3h-h1-void")
    assert sp_by["ts"] == batch_log.books_spread_by_engine(EVEN_SPREADS)["ts"]
    new = verdict(batch_log.books_even(scores, sp_by, EVEN_SPREADS, h2))
    assert round(new["total"]["bar"], 1) == 605332.9 and round(new["p90"]["bar"], 3) == 72.546
    assert new["total"]["engine"] == "vllm" and new["p90"]["group"] == "vllm-c1024-3h-h1-void"
    assert new["total"]["ref_label"] == "vh2" and new["total"]["this"][0]["met"] is False
    import pytest
    with pytest.raises(ValueError, match="no --spread group 'nope'"):
        batch_log.books_spread_by_engine(EVEN_SPREADS, {"vllm": "nope"})
    # rank: the books' choice by default, or the group and the hour named over the books' spreads and reads
    _, books = _rank_inputs()
    books = dict(books, ref="vh2", spreads=EVEN_SPREADS, reads=EVEN_READS,
                 spread_by_engine=batch_log.books_spread_by_engine(EVEN_SPREADS),
                 scores=dict(books["scores"], ref_total=611601.10902, p90={"ref": 74.61123, "ratio": 0.7}))
    ev = batch_log.rank_even(books)
    assert round(ev["total"]["bar"], 1) == 603999.3 and round(ev["p90"]["bar"], 3) == 71.703 and ev["p90"]["ref_label"] == "vh2"
    ev = batch_log.rank_even(books, {"vllm": "vllm-c1024-3h-h1-void"}, "vh2")
    assert round(ev["total"]["bar"], 1) == 605332.9 and round(ev["p90"]["bar"], 3) == 72.546
    assert ev["p90"]["group"] == "vllm-c1024-3h-h1-void" and ev["total"]["engine"] == "vllm"
    vh1 = batch_log.rank_even(books, {"vllm": "vllm-c1024-3h-h1-void"}, "vh1")
    assert abs(vh1["total"]["bar"] - 611721.39882 * (1 - 2 * 0.005124402546745055)) < 1e-6
    chosen = dict(books, spread_by_engine=sp_by, scores=dict(books["scores"], even={"ref": h2}))
    ev2 = batch_log.rank_even(chosen)  # books made with --even-spread / --even-ref: rank follows them
    assert ev2["total"]["bar"] == ev["total"]["bar"] and ev2["p90"]["bar"] == ev["p90"]["bar"]
    with pytest.raises(ValueError, match="not among the books' reads"):
        batch_log.rank_even(books, None, "h9")
    # the rank CLI
    itl, _ = _rank_inputs()
    cli = _rank_cli(tmp_path, itl, books) + ["--no-solve"]
    out = subprocess.run(cli + ["--even-spread", "vllm=vllm-c1024-3h-h1-void", "--even-ref", "vh2", "--out-json",
                                str(tmp_path / "r.json")], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    r = json.loads((tmp_path / "r.json").read_text())["even"]
    assert round(r["total"]["bar"], 1) == 605332.9 and round(r["p90"]["bar"], 3) == 72.546
    assert "even: P90 >= 72.546" in out.stdout and "total >= 605,332.9" in out.stdout
    assert "even's reference hour vh2; spreads: P90 1.384 % (vllm, vllm-c1024-3h-h1-void)" in out.stdout
    for args, why in ((["--even-spread", "vllm=nope"], "no --spread group 'nope'"),
                      (["--even-spread", "gpu=x"], "ENGINE ts or vllm"),
                      (["--even-ref", "h9"], "not among the books' reads")):
        bad = subprocess.run(cli + args, capture_output=True, text=True)
        assert bad.returncode == 2 and why in bad.stderr and "Traceback" not in bad.stderr, (args, bad.stderr)
    # the books CLI: --even-spread names the context group v3 (v2, v), --even-ref the hour v2
    files = _books_cli_files(tmp_path)
    done = _books_cli(files, "H", "--spread", "v3=context:v2,v", "--even-spread", "vllm=v3", "--even-ref", "v2",
                      "--out-json", str(tmp_path / "b.json"))
    assert done.returncode == 0, done.stderr
    b = json.loads((tmp_path / "b.json").read_text())
    bars = {x["score"]: x for x in b["scores"]["even"]["bars"] if x["basis"] == "verdict"}
    assert abs(bars["total"]["bar"] - 606000.0 * (1 - 2 * 0.005)) < 1e-6 and bars["total"]["group"] == "v3"
    assert abs(bars["p90"]["bar"] - 73.5 * (1 - 2 * 0.014)) < 1e-9 and bars["p90"]["ref_label"] == "v2"
    assert b["spread_by_engine"]["vllm"]["pooled decode ms/token"] == [0.006, "v3"]
    assert "Even (BOOKS_EVEN_RULE): the reference hour v2 less twice the larger spread" in done.stdout
    rk = batch_log.rank_even(b)
    assert rk["total"]["bar"] == bars["total"]["bar"] and rk["p90"]["ref_label"] == "v2"
    for args, why in ((["--even-spread", "vllm=nope"], "no --spread group 'nope'"),
                      (["--even-ref", "zz"], "not a request_times label")):
        bad = _books_cli(files, "H", *args)
        assert bad.returncode == 2 and why in bad.stderr and "Traceback" not in bad.stderr, (args, bad.stderr)


def _books_like(label, ref_measured, this_measured, p90_this, pieces, p90_pieces, dec_rows, gaps_excess):
    rounds = {"window_s": 3600.0, "decode_only": {"per_s": 14.0, "ms": {"mean": 35.0}, "share": 0.5,
                                                  "rows_rank_mean": 70.0, "rows_busiest_mean": dec_rows,
                                                  "rows_busiest_over_avg": dec_rows / 70.0},
              "prompt_carrying": {"per_s": 0.9, "decode_only_between_mean": 16.0, "seconds_between_mean": 1.1,
                                  "ms": {"mean": 560.0}, "share": 0.5, "prompt_tokens_sum_mean": 187000.0,
                                  "prompt_tokens_busiest_over_avg": 1.33, "rows_busiest_over_avg": 1.15,
                                  "prompt_tokens_per_s": 169000.0},
              "host_gaps": {"excess_s": gaps_excess}, "outside_rounds_s": 0.0, "tokens_a_step": 3.49,
              "seen": {"LD_ms": 35.0, "LM_ms": 580.0, "mix_row_share": 0.057}, "rebuilt_pooled_ms": this_measured}
    pp = {k: {"equal_work": 6.0, "imbalance": -1.0, "load": 5.0, "rest": 0.5, "phi_this": 1.2, "x_bar_this": 70.0,
              "x_max_this": dec_rows} for k in ("decode", "prompt")}
    return {"this": label, "ref": "v", "rounds": {label: rounds},
            "pieces": {"per_pass": pp,
                       "pooled": {"pieces": pieces, "this_measured": this_measured, "ref_measured": ref_measured},
                       "p90": {"pieces": p90_pieces, "this_p90_ms": p90_this}},
            "steer_base": {"open": {"terms": {"p_ms": this_measured, "ttft_s": 3.6, "gpus": 8}}, "closed": None},
            "steer_fit": None}


def test_books_against_books_each_change_to_its_kind_of_round() -> None:
    """r1-books2: books --against: against the same reference the pieces' differences add up to the measured
    differences of pooled ms and ITL p90, and each is booked to the kind of round it acts on"""
    pa = {"a_decode_only_equal_work": 1.70, "b_prompt_carrying_equal_work": 2.48, "c_cadence_mix_row_share": 2.47,
          "c_prompt_work_a_round": -1.06, "d_imbalance_decode_only": -0.05, "d_imbalance_prompt_carrying": 0.88,
          "e_host_gaps_and_outside": 0.14, "f_decode_rows_carried": 1.25}
    pe = dict(pa, d_imbalance_decode_only=-0.43, f_decode_rows_carried=1.37)
    qa = {"a_decode_only_equal_work": 1.7, "c_cadence_long_gap_share": 1.65, "d_imbalance_decode_only": -0.05,
          "f_band_selection": 0.15}
    qe = dict(qa, c_cadence_long_gap_share=1.32, f_band_selection=0.62)
    b = _books_like("H", 11.47, 11.47 + sum(pa.values()), 13.4 + sum(qa.values()), pa, qa, 87.4, 26.6)
    e = _books_like("F", 11.47, 11.47 + sum(pe.values()), 13.4 + sum(qe.values()), pe, qe, 79.0, 18.8)
    a = batch_log.books_against(b, e)
    m = a["measured"]
    assert a["same_reference"] is True
    assert abs(m["pooled_pieces_sum"] - m["pooled_ms"]) < 1e-12 and abs(m["pooled_ms"] - (0.38 - 0.12)) < 1e-12
    assert abs(m["p90_pieces_sum"] - m["itl_p90_ms"]) < 1e-12
    names = [x["piece"] for x in a["pieces"]]
    assert "c_cadence_long_gap_share" not in names and names.count("f_band_selection") == 1
    assert abs(a["by_kind"]["decode-only"]["pooled_difference"] - 0.38) < 1e-12
    assert abs(a["by_kind"]["load"]["pooled_difference"] + 0.12) < 1e-12
    assert abs(a["by_kind"]["cadence"]["p90_difference"] - 0.33) < 1e-12
    rows = {r["row"]: r for r in a["rows"]}
    assert abs(rows["decode-only: busiest rank's rows"]["difference"] - 8.4) < 1e-9
    assert abs(rows["host gaps: excess share of window"]["difference"] - 7.8 / 3600.0) < 1e-12
    assert "## Against F (BOOKS_AGAINST_RULE)" in batch_log.render_books_against(a)


def _books_fit(a, b, x_mean, n=200, r2=0.9, rms=2.0):
    return {"a": a, "b": b, "n": n, "r2": r2, "rms": rms, "x_mean": x_mean}


def _books_bins(lo_step, ms, passes):
    return [{"lo": lo_step * i, "hi": lo_step * (i + 1), "passes": p, "ms_p50": m} for i, (m, p) in enumerate(zip(ms, passes))]


def _books_cli_files(d: Path, label="H", slower=0.0):
    """books' four inputs as their producers write them, small: TokenSpeed's itl-budget --timeline --carried-view
    --band --chunk-split --step-split --step-split-model both --out-json (it), the reference's vllm-steps --dp-steps
    --carried-view --acceptance --json (st) and itl-budget --aiperf --band --out-json (ref_itl), and request_times.py
    --json (rt) with the TokenSpeed run `label`, the reference v, sides s1, s2, hours h1, h2 and the reference's v2, and
    two groups. `slower` ms on the TokenSpeed run's decode-only rounds (an earlier run for --against)."""
    it, st, _, _ = _books_inputs()
    ssx = it["step_split_max"][0]
    for t in ssx["terms"]:
        if t["term"] == "decode_only_length":
            t["this"] += slower; t["equal_work_ms_a_pass"] += slower; t["ms_per_token"] += (1 - 0.06) * slower / 3.5
    ssx["this_rebuilt_ms"] += (1 - 0.06) * slower / 3.5
    it["step_split"] = [{"terms": ssx["terms"], "ref_outside_steps_share_mean": 0.001}]
    su = it["timeline"]["summary"]
    su.update({"window_s": 3600.0, "outside_rounds_s": 1.5, "host_gaps": {"n": 40, "s": 3.0, "excess_s": 1.5},
               "cadence": {"decode_only_between": {"mean": 16.0}, "seconds_between": {"mean": 1.1}},
               "kinds": {"decode-only": {"n": 50000, "per_s": 13.9, "mean": 30.0 + slower, "p50": 29.0, "p90": 35.0,
                                         "p99": 40.0, "s": 1500.0, "share": 0.4167},
                         "mix": {"n": 3000, "s": 1700.0, "mean": 500.0, "p50": 480.0, "p90": 700.0, "p99": 900.0},
                         "prefill-only": {"n": 300, "s": 90.0}},
               "fits": {"decode_by_sum_rows": _books_fit(10.0 + slower, 0.03, 560.0),
                        "decode_by_max_rows": _books_fit(10.0 + slower, 0.2, 80.0),
                        "extend_by_sum_tokens": _books_fit(100.0, 0.0015, 200000.0),
                        "extend_by_max_tokens": _books_fit(100.0, 0.012, 30000.0)}})
    su["carried_view"].update({"balance": {"mean_max_rows": 80.0, "max_over_mean": 1.14},
                               "extend": {"tokens_plain_mean": 190000.0, "tokens_row_weighted": 200000.0,
                                          "tokens_max_rank_plain_mean": 30000.0, "prompt_tokens_per_s": 170000.0},
                               "decode_bins": {"sum_rows": _books_bins(100, [25.0, 30.0, 34.0], [40, 50, 60]),
                                               "max_rows": _books_bins(40, [26.0, 31.0], [50, 60])},
                               "extend_bins": {"sum_tokens": _books_bins(100000, [400.0, 520.0], [35, 40]),
                                               "max_tokens": _books_bins(20000, [410.0, 530.0], [35, 40])}})
    su["carried"].update({"decode-only": {"decode_rows_sum": {"mean": 550.0}, "decode_rows_max_row_weighted": 82.0},
                          "mix": {"prompt_tokens_sum_row_weighted": 200000.0, "decode_rows_sum": {"mean": 540.0},
                                  "decode_rows_max_rank": {"mean": 78.0}}})
    it["timeline"]["reconciliation"].update({
        "acceptance_source": "aiperf", "predicted_pooled_ms_per_token": ssx["this_rebuilt_ms"],
        "measured_pooled_ms_per_token": ssx["this_rebuilt_ms"] - 0.09,
        "parts_ms_per_token": {"decode-only": 7.6, "mix": 8.6}, "imbalance_ms_per_token": 0.3})
    gaps = {"short_gap_length": (34.0, 22.0), "long_gap_length": (580.0, 450.0), "long_gap_share": (0.058, 0.04),
            "tokens_per_chunk": (3.48, 3.5)}
    it["chunk_split"]["terms"] = [{"term": k, "this": a, "ref": b} for k, (a, b) in gaps.items()]

    def band(s_, short, long_, k, p90, mean):
        return {"band": {"terms": {"s": s_, "short_gap_ms": short, "long_gap_ms": long_, "tokens_per_chunk": k},
                         "gap_itl_mean_ms": ((1 - s_) * short + s_ * long_) / k}, "itl_p90_ms": p90,
                "all": {"itl_mean_ms": mean}}
    it["itl_band"] = band(0.058, 36.0, 620.0, 3.48, 20.0, 18.0)
    ref_itl = {"itl_band": band(0.04, 23.0, 470.0, 3.5, 15.44, 11.5)}
    st["seconds"] = 3600.0
    dp = st["dp_steps"]
    dp["kinds"]["decode_only"].update({"steps": 90000, "per_s": 25.0, "s": 1800.0, "max_decode_rows_row_weighted": 60.0,
                                       "max_ms": {"mean": 20.0, "p50": 19.0, "p90": 24.0, "p99": 30.0},
                                       "mean_ms": {"mean": 19.5}, "sum_decode_rows": {"mean": 390.0},
                                       "max_decode_rows": {"mean": 58.0}})
    dp["kinds"]["prompt"].update({"steps": 3500, "per_s": 0.97, "s": 1400.0, "max_prompt_tokens_row_weighted": 32000.0,
                                  "max_ms": {"mean": 400.0, "p50": 390.0, "p90": 500.0, "p99": 650.0},
                                  "mean_ms": {"mean": 398.0}, "sum_prompt_tokens": {"mean": 205000.0},
                                  "max_prompt_tokens": {"mean": 31000.0}, "sum_decode_rows": {"mean": 380.0},
                                  "max_decode_rows": {"mean": 57.0}})
    dp["kinds"]["idle"] = {"s": 2.0}
    dp["carried_view"] = {"balance": {"max_over_mean": 1.19},
                          "extend": {"seconds_between": {"mean": 1.03}, "prompt_tokens_per_s": 199000.0},
                          "decode_bins": {"sum_rows": _books_bins(100, [17.0, 19.0, 21.0], [100, 120, 30]),
                                          "max_rows": _books_bins(40, [18.0, 20.0], [150, 100])},
                          "extend_bins": {"sum_tokens": _books_bins(100000, [300.0, 410.0], [60, 70]),
                                          "max_tokens": _books_bins(20000, [305.0, 415.0], [60, 70])}}
    dp["row_weighted_dp_steps"] = {"per_token": {"acceptance": 3.5, "ms_per_token": 7.85, "prompt_part": 4.6,
                                                 "decode_only_part": 3.25},
                                   "decode_only": {"ms": 20.0}, "prompt": {"ms": 400.0, "row_share": 0.04}}
    dp["fits"] = {"decode_by_sum_rows": _books_fit(8.0, 0.03, 400.0), "decode_by_max_rows": _books_fit(8.0, 0.2, 60.0),
                  "prompt_by_sum_tokens": _books_fit(50.0, 0.0017, 210000.0),
                  "prompt_by_max_tokens": _books_fit(50.0, 0.011, 32000.0)}

    def rec(lab, total, p90, pooled, cycle, pause):
        return {"label": lab, "total_tput_per_gpu": total, "output_tput_per_gpu": total / 120, "intvty_p90": p90,
                "throughput_terms": {"pooled_ms_per_token": pooled, "ttft_part_s": 3.6, "decode_tokens_per_request": 300.0,
                                     "input_tokens_mean": 60000.0, "output_tokens_mean": 500.0},
                "request_time_mean_s": 9.0, "ttft_mean_s": 3.6, "ttft_p50_s": 1.2, "ttft_p90_s": 9.5, "requests": 30000,
                "span_s": 3600.0, "requests_per_s": 8.3,
                "session_rule": {"busy_sessions": 900.0 + 10 * cycle, "pause_per_request_s": pause, "cycle_s": cycle},
                "num_gpus": 8}
    this_pooled = ssx["this_rebuilt_ms"] - 0.09
    ref_pooled = ssx["ref_rebuilt_ms"] + 0.03
    recs = [rec(label, 490000.0 - 3000.0 * slower, 49.0, this_pooled, 30.0 + slower, 20.0),
            rec("v", 600000.0, 75.0, ref_pooled, 26.0, 19.0), rec("v2", 606000.0, 73.5, ref_pooled + 0.05, 26.5, 19.2),
            rec("s1", 480000.0, 48.0, this_pooled + 0.1, 30.5, 20.3), rec("s2", 484000.0, 48.4, this_pooled + 0.05, 30.2, 20.1),
            rec("h1", 491000.0, 49.1, this_pooled - 0.02, 29.8, 19.9), rec("h2", 492000.0, 49.2, this_pooled - 0.03, 29.6, 19.8)]
    groups = [{"labels": ["h1", "h2"], "rows": [{"metric": "total tok/s/GPU", "sd_rel": 0.002},
                                                {"metric": "P90 interactivity tok/s/user", "sd_rel": 0.0015},
                                                {"metric": "pooled decode ms/token", "sd_rel": 0.002}]},
              {"labels": ["v", "v2"], "rows": [{"metric": "total tok/s/GPU", "sd_rel": 0.006},
                                               {"metric": "P90 interactivity tok/s/user", "sd_rel": 0.02},
                                               {"metric": "pooled decode ms/token", "sd_rel": 0.004}]},
              {"labels": ["v2", "v"], "rows": [{"metric": "total tok/s/GPU", "sd_rel": 0.005},
                                               {"metric": "P90 interactivity tok/s/user", "sd_rel": 0.014},
                                               {"metric": "pooled decode ms/token", "sd_rel": 0.006}]}]
    files = {}
    for name, obj in (("itl-ts", it), ("steps-v", st), ("itl-v", ref_itl), ("rt", {"inputs": recs, "groups": groups})):
        files[name] = d / f"{name}-{label}.json"
        files[name].write_text(json.dumps(obj))
    return files


def _books_cli(files, label, *extra, rungs="0.75,0.80,0.85,0.90,0.95,1.0"):
    ratios = ["--rungs", rungs] if rungs is not None else []
    return subprocess.run([sys.executable, str(HERE / "batch_log.py"), "books", "--ts", f"{label}={files['itl-ts']}",
                           "--ref", f"v={files['steps-v']}", "--ref-itl", str(files["itl-v"]),
                           "--request-times", str(files["rt"]), "--steer-fit", "h1,h2,s1",
                           "--side-hour", "B=s1,s2:h1,h2", "--spread", "ts-hours=ts:h1,h2",
                           "--spread", "v-hours=vllm:v,v2", *ratios, *extra], capture_output=True, text=True)


def test_books_cli_end_to_end_from_small_inputs(tmp_path) -> None:
    """books_main and render_books through the CLI on small inputs of the four producers' shapes: the report and
    --out-json are books() of the same files in process (labels, --side-hour, --spread, --steer-fit and --hour parsed
    as documented), every section is rendered, the pooled pieces add up to the measured gap, a side is moved to an hour
    by the hours' mean over the sides' mean and the even bars take the larger spread; --hour, --read and --rungs; --against
    an earlier run's --out-json adds its section, whose pieces' differences add up to the measured difference; a
    missing input is a usage error."""
    files = _books_cli_files(tmp_path)
    out = tmp_path / "books-H.json"
    done = _books_cli(files, "H", "--out-json", str(out))
    assert done.returncode == 0, done.stderr
    load = lambda k: json.loads(files[k].read_text())  # noqa: E731
    want = batch_log.books(load("itl-ts"), load("steps-v"), load("itl-v"), load("rt"), "H", "v", ["h1", "h2", "s1"],
                           [("B", ["s1", "s2"], ["h1", "h2"])], True, (0.75, 0.80, 0.85, 0.90, 0.95, 1.0),
                           [("ts-hours", "ts", ["h1", "h2"]), ("v-hours", "vllm", ["v", "v2"])], 30, [])
    assert done.stdout == batch_log.render_books(want) + "\n"
    got = json.loads(out.read_text())
    assert got == json.loads(json.dumps(want, sort_keys=True, default=str))
    for section in ("# books: H against v (BOOKS_RULE)", "## Reads (request_times.py)", "## Per-round table",
                    "## Equal work (fits at the reference's row-weighted work)", "## Pieces a pass (busiest-rank fits)",
                    "## The books: pieces of the gap (H - v)", "## Models", "## Spreads (relative sd)",
                    "## The gap in each score against the rungs", "Even (BOOKS_EVEN_RULE)"):
        assert section in done.stdout, section
    assert "## Against" not in done.stdout
    po = got["pieces"]["pooled"]
    assert abs(sum(po["pieces"].values()) - po["measured_gap"]) < 1e-12
    rts = {r["label"]: r for r in load("rt")["inputs"]}
    assert abs(po["measured_gap"] - (rts["H"]["throughput_terms"]["pooled_ms_per_token"]
                                     - rts["v"]["throughput_terms"]["pooled_ms_per_token"])) < 1e-12
    sc = got["scores"]
    side = (491000.0 + 492000.0) / (480000.0 + 484000.0)
    assert abs(sc["side_to_hour"][0]["hour_over_side"] - side) < 1e-12
    assert sc["total"][0]["basis"].startswith("side x B") and abs(sc["total"][0]["this_total"] - 490000.0 * side) < 1e-6
    assert [x["basis"] for x in sc["total"]][1:] == ["steering model, closed loop over the --steer-fit hours (estimate)",
                                                     "side against hour as measured (lengths differ: not a verdict)"]
    bars = {x["score"]: x for x in sc["even"]["bars"] if x["basis"] == "verdict"}
    assert bars["total"]["engine"] == "vllm" and abs(bars["total"]["bar"] - 600000.0 * (1 - 2 * 0.006)) < 1e-6
    assert abs(bars["p90"]["bar"] - 75.0 * (1 - 2 * 0.02)) < 1e-9
    assert [r["label"] for r in got["reads"]] == ["H", "v"] and got["steer_fit"]["runs"] == ["h1", "h2", "s1"]
    # --hour: the run is an hour (one basis, hour against hour); --read picks the reads' rows; --rungs the rungs
    hour = _books_cli(files, "H", "--hour", "--read", "h1", "--read", "v2",
                      "--out-json", str(tmp_path / "hour.json"), rungs="0.8,0.82")
    assert hour.returncode == 0, hour.stderr
    h = json.loads((tmp_path / "hour.json").read_text())
    assert [x["basis"] for x in h["scores"]["total"]] == ["hour against hour"] and h["scores"]["rungs"] == [0.8, 0.82]
    assert h["scores"]["total"][0]["rungs_met"] == [0.8] and [r["label"] for r in h["reads"]] == ["h1", "v2"]
    assert "| hour against hour | 490,000.0 | 600,000.0 | 0.8167 | 0.8 |" in hour.stdout
    # --against an earlier run's books (F: its decode-only rounds 2 ms slower), the same reference
    earlier = _books_cli_files(tmp_path, "F", slower=2.0)
    assert _books_cli(earlier, "F", "--out-json", str(tmp_path / "books-F.json")).returncode == 0
    ag = _books_cli(files, "H", "--against", str(tmp_path / "books-F.json"), "--out-json", str(tmp_path / "ag.json"))
    assert ag.returncode == 0, ag.stderr
    assert ag.stdout.startswith(done.stdout.rstrip("\n")) and "## Against F (BOOKS_AGAINST_RULE): what changed" in ag.stdout
    a = json.loads((tmp_path / "ag.json").read_text())["against"]
    assert a["same_reference"] is True and a["this"] == "H" and a["earlier"] == "F"
    m = a["measured"]
    assert abs(m["pooled_pieces_sum"] - m["pooled_ms"]) < 1e-12 and m["pooled_ms"] < 0  # H is the faster
    assert abs(m["pooled_ms"] + (1 - 0.06) * 2.0 / 3.5) < 1e-12
    assert abs(a["by_kind"]["decode-only"]["pooled_difference"] + (1 - 0.06) * 2.0 / 3.5) < 1e-12
    bad = _books_cli(files, "H", rungs=None)
    assert bad.returncode == 2 and "required: --rungs" in bad.stderr and not bad.stdout
    bad = subprocess.run([sys.executable, str(HERE / "batch_log.py"), "books", "--ref", f"v={files['steps-v']}"],
                         capture_output=True, text=True)
    assert bad.returncode == 2 and "--ts" in bad.stderr


def test_rebalance_by_age_books_balance_by_the_live_rows_age_and_fits_the_cost() -> None:
    """r3-e1: rebalance --by-age. Two layers over four rebalances: layer 0 replans at k 1 and 3, layer 1 only at k 1
    (the gain gate keeps it after). At k 2 both rows are age 1; at k 3 layer 0 is age 2 and layer 1 age 2; at k 4
    layer 0 is age 1 (replanned at 3) and layer 1 age 3. The cost: net = 10 + 2 x device ms exactly, and each chunk's
    device ms = 0.5 + 0.1 x its busiest rank's received slots."""
    def rb(k, replanned, obs, exp, device, slots):
        return {"k": k, "net_cost_ms": 10.0 + 2.0 * device, "chunks": [{"layers": replanned}],
                "models": {"target": {"commit": {"moved_slots": 8 * slots}}},
                "logged": {"target": {"device_ms_sum_of_max": device,
                                      "chunks": [{"most_received": slots, "device_ms_max": 0.5 + 0.1 * slots}],
                                      "balance_by_layer": {
                                          "observed decode": {"0": obs[0], "1": obs[1]},
                                          "observed prefill": {"0": obs[0] - 0.01, "1": obs[1] - 0.01},
                                          "observed total": {"0": obs[0], "1": obs[1]},
                                          "expected decode": {"0": exp, "1": exp}}}}}
    rbs = [rb(1, [0, 1], (1.5, 1.5), 1.0, 30.0, 100), rb(2, [], (1.02, 1.04), 1.02, 1.0, 0),
           rb(3, [0], (1.06, 1.08), 1.01, 12.0, 20), rb(4, [], (1.03, 1.10), 1.03, 2.0, 0)]
    age = batch_log.rebalance_by_age(rbs, from_k=2)
    dec = {a["age"]: a for a in age["by_age"]["observed decode"]}
    assert sorted(dec) == [1, 2, 3]
    assert dec[1]["n"] == 3 and abs(dec[1]["mean"] - (1.02 + 1.04 + 1.03) / 3) < 1e-12
    assert dec[2]["n"] == 2 and abs(dec[2]["mean"] - 1.07) < 1e-12 and dec[3]["n"] == 1 and dec[3]["mean"] == 1.10
    assert abs({a["age"]: a for a in age["by_age"]["observed prefill"]}[3]["mean"] - 1.09) < 1e-12
    s = age["series"]["observed decode"]
    assert s["n"] == 3 and abs(s["mean"] - (1.03 + 1.07 + 1.065) / 3) < 1e-12 and abs(s["median"] - 1.065) < 1e-12
    assert age["series"]["expected decode"]["n"] == 3 and age["series"]["expected prefill"]["n"] == 0
    f = age["net_on_device"]
    assert abs(f["b0"] - 10.0) < 1e-9 and abs(f["b1"] - 2.0) < 1e-9 and f["n"] == 4 and f["rmse"] < 1e-9
    c = age["chunk_device_on_slots"]
    assert abs(c["b0"] - 0.5) < 1e-9 and abs(c["b1"] - 0.1) < 1e-9
    assert [r["replanned_layers"] for r in age["per_rebalance"]] == [2, 0, 1, 0]
    assert age["per_rebalance"][0]["busiest_slots"] == 100 and age["per_rebalance"][2]["moved_slots"] == 160
    md = batch_log.rebalance_age_markdown(age)
    assert "| observed decode | 1.0300 (n 3) | 1.0700 (n 2) | 1.1000 (n 1) |" in md
    # only the pooled age (max_age, default 8) is named with a "+": age 3 here is age 3 alone
    assert "| series | age 1 | age 2 | age 3 |" in md
    assert "| series | age 1 | age 2+ |" in batch_log.rebalance_age_markdown(batch_log.rebalance_by_age(rbs, 2, max_age=2))
    assert "net cost ms = b0 + b1 x device ms: b0 10.000" in md and "b1 0.1000" in md
    assert "Medians over the rebalances of k >= 2: replanned layers 0, moved slots 0" in md
    assert "net cost ms 14.0 (snapshot block -, commit through the last chunk -)" in md and "GB written -" in md
    blocks = dict(rbs[1], net_costs=[{"max_excess_ms": 3.0}, {"max_excess_ms": 9.0}],
                  logged={**rbs[1]["logged"], "target": {**rbs[1]["logged"]["target"], "bytes_written": 2e9,
                                                        "snapshot": {"reduce_ms_max": 1.5}}})
    row = batch_log.rebalance_by_age([blocks], from_k=1)["per_rebalance"][0]
    assert (row["net_snapshot_ms"], row["net_apply_ms"], row["reduce_ms"], row["bytes_written"]) == (3.0, 9.0, 1.5, 2e9)
    # A layer never replanned has no age, and too few rebalances give no fit.
    lone = batch_log.rebalance_by_age([rb(5, [], (1.0, 1.0), 1.0, 1.0, 0)], from_k=1)
    assert lone["by_age"] == {} and lone["net_on_device"] is None


def test_rebalance_by_age_cli(tmp_path) -> None:
    """--by-age K adds the by_age block to --json and its section after the markdown tables."""
    stalls = {101: 5.0, 120: 2.0, 121: 30.0, 122: 20.0, 251: 0.0, 270: 0.0, 271: 40.0, 272: 10.0}
    lines = _in_utc(lambda: log_fixtures.rebalance_log(T, rebalances=((100, 101, 120, 1000), (250, 251, 270, 2000)),
                                                       stalls=stalls, cost_lines=True))
    log = tmp_path / "server.log"
    log.write_text("".join(lines))
    env = {**os.environ, "TZ": "UTC"}
    base = [sys.executable, str(HERE / "batch_log.py"), "rebalance", str(log), "--layers-per-chunk", "2",
            "--slot-bytes", str(PETIT_SLOT_BYTES), "--log-utc-offset", "+00:00"]
    res = json.loads(subprocess.run(base + ["--json", "--by-age", "1"], capture_output=True, text=True, env=env,
                                    check=True).stdout)
    assert res["by_age"]["from_k"] == 1 and len(res["by_age"]["per_rebalance"]) == 2
    md = subprocess.run(base + ["--by-age", "1"], capture_output=True, text=True, env=env, check=True).stdout
    assert "### Balance by the live row's age and the cost fits (rebalance --by-age 1)" in md
    plain = subprocess.run(base, capture_output=True, text=True, env=env, check=True).stdout
    assert "Balance by the live row's age" not in plain and md.startswith(plain.rstrip("\n"))


def test_rebalance_totals_give_the_plans_balance_medians() -> None:
    """r1-books2: rebalance_totals' medians of the live plan's observed balance at the snapshot, the committed plan's
    expected balance and the layers the gain gate kept"""
    def rb(k, s_mean, c_mean, kept):
        return {"k": k, "net_cost_ms": 100.0 * k,
                "models": {"target": {"snapshot": {"mean": s_mean, "busiest_over_mean_of_mean": 1 / s_mean},
                                      "commit": {"moved_slots": 10 * k, "mean": c_mean,
                                                 "busiest_over_mean_of_mean": 1 / c_mean},
                                      "hold": {"kept": kept, "layers": 40, "min_gain": 0.01}}}}
    t = batch_log.rebalance_totals([rb(1, 0.98, 0.995, 10), rb(2, 0.99, 0.997, 20), rb(3, 0.97, 0.999, 30)],
                                   (0.0, 100.0), slot_bytes=PETIT_SLOT_BYTES)
    assert t["median_snapshot_mean"] == 0.98 and t["median_commit_mean"] == 0.997 and t["median_layers_kept"] == 20
    assert abs(t["median_snapshot_busiest_over_mean"] - 1 / 0.98) < 1e-12 and t["moved_slots"] == 60
    assert abs(t["net_cost_share_of_window"] - 600.0 / 100000.0) < 1e-12


def test_carried_view_decode_bins() -> None:
    ps = [{"kind": "decode-only", "ms": 20.0 + i, "t0": i * 0.1, "T": 0, "Tmax": 0, "R": 40 + 30 * i, "Rmax": 6 + 4 * i,
           "n": 8} for i in range(6)]
    cv = batch_log.carried_view(ps, 1.0, fit_max_ms=1000.0)
    sb = {(b["lo"], b["hi"]): b for b in cv["decode_bins"]["sum_rows"]}
    assert sb[(0, 50)]["passes"] == 1 and sb[(50, 100)]["passes"] == 1 and sb[(100, 150)]["passes"] == 2
    assert sb[(100, 150)]["ms_p50"] == 22.5 and sb[(100, 150)]["R_mean"] == 115.0
    mb = {(b["lo"], b["hi"]): b for b in cv["decode_bins"]["max_rows"]}
    assert sum(b["passes"] for b in mb.values()) == 6 and mb[(8, 16)]["R_mean"] == 85.0


def _rank_inputs():
    summ = {"window_s": 2400.0, "ranks": list(range(8)),
            "kinds": {"decode-only": {"mean": 34.0, "n": 34000}, "mix": {"n": 2160, "s": 1210.0},
                      "prefill-only": {"n": 0, "s": 0.0}},
            "cadence": {"decode_only_between": {"mean": 16.0}},
            "fits": {"extend_by_max_tokens": {"a": -100.0, "b": 0.021},
                     "decode_by_sum_rows": {"a": 18.6, "b": 0.0273, "x_mean": 550.0}},
            "carried_view": {"extend": {"tokens_plain_mean": 187000.0, "tokens_max_rank_plain_mean": 31000.0,
                                        "prompt_tokens_per_s": 169000.0}}}
    itl = {"timeline": {"summary": summ, "reconciliation": {"acceptance": 3.49, "measured_pooled_ms_per_token": 19.0}},
           "itl_band": {"itl_p90_ms": 20.3, "band": {"terms": {"s": 0.057, "short_gap_ms": 35.7, "long_gap_ms": 580.0,
                                                                "tokens_per_chunk": 3.49}}}}
    fit = {"busy_sessions": [1057.0, 4.91], "decode_tokens": [1116.4, -3.187], "output_tokens": [1117.4, -3.187],
           "pause_s": [18.9, 0.0208], "prompt_tokens": [163495.0, -772.9], "runs": ["h1", "h2"]}
    books = {"steer_fit": fit, "steer_base": {"open": {"terms": {"p_ms": 19.0, "ttft_s": 3.69, "measured_total": 480000.0}}},
             "scores": {"total": [{"this_total": 496000.0}], "ref_total": 606000.0, "p90": {"ref": 72.6, "ratio": 49.26 / 72.6}},
             "spread_by_engine": {"ts": {"P90 interactivity tok/s/user": [0.0015, "a"], "total tok/s/GPU": [0.002, "a"]},
                                  "vllm": {"P90 interactivity tok/s/user": [0.0108, "b"], "total tok/s/GPU": [0.0048, "b"]}}}
    return itl, books


def test_rank_predict_baseline_and_directions() -> None:
    itl, books = _rank_inputs()
    z = batch_log.rank_predict(itl, books, {}, budget=32768)
    for k in ("A", "B", "Bc", "Ar", "Bcr"):
        assert abs(z[k]["pooled_change_ms"]) < 1e-9 and abs(z[k]["total"] - 496000.0) < 1e-6
        assert abs(z[k]["p90_interactivity"] - 1e3 / 20.3) < 1e-9
    r = batch_log.rank_predict(itl, books, {"d": -2.0}, budget=32768)
    cp = batch_log.closed_loop_predict(itl["timeline"], {"d": -2.0}, itl["itl_band"])
    assert abs(r["A"]["pooled_ms"] - cp["predictions"]["A"]["pooled_itl_ms"]) < 1e-12
    # a faster decode round: the closed loop brings more prompt tokens (Bc above B) and frees decode rows (Ar below A)
    assert r["Bc"]["rho_x"] > 1 and r["Bc"]["pooled_ms"] > r["B"]["pooled_ms"]
    assert r["Ar"]["rows_d_ms"] < 0 and r["Ar"]["pooled_ms"] < r["A"]["pooled_ms"]
    assert r["A"]["total"] > 496000.0 and r["A"]["lower_ratio"] == min(r["A"]["p90_ratio"], r["A"]["total_ratio"])
    t = batch_log.rank_predict(itl, books, {"ttft_s": 0.3}, budget=32768)
    assert abs(t["A"]["pooled_change_ms"]) < 1e-12 and t["A"]["total"] < 496000.0


# H2 (r2-h2-H, TokenSpeed's hour without S1) as books.sh's itl-budget --timeline --carried-view --band reads it (its
# itl-H2-vh2.json; r2-s2r section 1): the summary values closed_loop_predict and rank read, and its band's terms
H2_SUMMARY = {
    "window_s": 3600.0, "ranks": list(range(8)),
    "kinds": {"decode-only": {"mean": 34.594240871908035, "n": 51570, "s": 1784.0250017642975},
              "mix": {"n": 3222, "s": 1813.54288315773, "mean": 562.8624714952607, "p90": 644.6388959884644},
              "prefill-only": {"n": 6, "s": 2.6963281631469727}},
    "cadence": {"decode_only_between": {"mean": 15.980477223427332}},
    "fits": {"extend_by_max_tokens": {"a": -100.24324296899852, "b": 0.021012235158194455},
             "extend_by_sum_tokens": {"a": 280.87974970242806, "b": 0.0015084642067780174},
             "decode_by_sum_rows": {"a": 18.50720577458036, "b": 0.027438686315794953, "x_mean": 564.7491721531809}},
    "carried_view": {"extend": {"tokens_plain_mean": 186793.82744733582, "tokens_max_rank_plain_mean": 31548.03810408922,
                                "prompt_tokens_per_s": 167491.79861111112}}}
H2_BAND = {"itl_p90_ms": 20.14187404968193, "band": {"terms": {
    "s": 0.061142727598913725, "short_gap_ms": 36.583102032985835, "long_gap_ms": 586.7855546966757,
    "tokens_per_chunk": 3.4834132410065077}}}


def test_closed_loop_tail_band_prices_s1_on_h2_near_h3() -> None:
    """CLOSED_LOOP_PREDICT_RULE's tail band (r2-s2r 2.1 and 2.3): S1 (chunk balance 1.3) on H2's books, phi 1.3511 ->
    1.2587 (the replay's busiest over mean; H3 measured 1.2609). Its mean round moves 562.9 -> 517.3 ms (0.919x), its
    p90 round (at the summed fit's 241,145 tokens, busiest rank at the budget either way) not at all, so the tail band
    gives H2's own P90 49.65 where the mean band gave 51.78 (the replay: 51.79 mean band, 49.70 tail band). H3 measured
    49.955 with D4w's decode tables (D4: d -0.338), which the tail band prices at 49.89; the mean band's 52.04 was the
    over-prediction (rank's S1 + D4w Ar read 52.81). A balance that brings the p90 round's busiest rank under the
    budget (phi 1.0) moves the tail too; without the mix p90 the tail band is the mean band."""
    tl = {"summary": H2_SUMMARY, "reconciliation": {"acceptance": 3.4929211747468707,
                                                    "measured_pooled_ms_per_token": 18.93804901297126}}
    h3_p90 = 49.955
    cp = batch_log.closed_loop_predict(tl, {"phi": 1.2587}, H2_BAND)
    A = cp["predictions"]["A"]
    assert abs(cp["baseline"]["tail"]["T90"] - 241145.36) < 0.1 and cp["baseline"]["tail"]["Tmax90"] == 32768
    assert abs(A["M_ms"] - 517.3) < 0.1 and A["tail_ratio"] == 1.0 and A["tail_basis"] == "p90"
    assert abs(A["p90_interactivity_mean_band"] - 51.79) < 0.02          # the replay's mean band
    assert abs(A["p90_interactivity"] - 1e3 / 20.14187404968193) < 1e-9   # H2's own: the tail round did not move
    assert abs(A["p90_interactivity"] - 49.70) < 0.06                     # the replay's tail band
    assert abs(A["p90_interactivity"] / h3_p90 - 1) < 0.007 and A["p90_interactivity_mean_band"] / h3_p90 - 1 > 0.03
    with_d4w = batch_log.closed_loop_predict(tl, {"phi": 1.2587, "d": -0.338}, H2_BAND)["predictions"]["A"]
    assert abs(with_d4w["p90_interactivity"] - h3_p90) < 0.1 and with_d4w["p90_interactivity_mean_band"] > 52.0
    # the tail moves where its busiest rank falls under the budget: phi 1.0 puts it at 241,145 / 8 = 30,143 tokens
    even = batch_log.closed_loop_predict(tl, {"phi": 1.0}, H2_BAND)["predictions"]["A"]
    assert abs(even["M90_ms"] - (644.6388959884644 + 0.021012235158194455 * (241145.36138911938 / 8 - 32768))) < 1e-6
    assert even["p90_interactivity"] < even["p90_interactivity_mean_band"]
    # an intercept change moves the tail round by the same ms; no mix p90: the tail band is the mean band
    a = batch_log.closed_loop_predict(tl, {"a": -30.0}, H2_BAND)["predictions"]["A"]
    assert abs(a["M90_ms"] - (644.6388959884644 - 30.0)) < 1e-9
    import copy
    nop90 = copy.deepcopy(tl)
    del nop90["summary"]["kinds"]["mix"]["p90"]
    m = batch_log.closed_loop_predict(nop90, {"phi": 1.2587}, H2_BAND)["predictions"]["A"]
    assert m["tail_basis"] == "mean" and m["itl_p90_ms"] == m["itl_p90_ms_mean_band"] == A["itl_p90_ms_mean_band"]
    assert "| A |" in batch_log.render_closed_loop_predict(cp, "H2")
    # rank prices P90 interactivity by the tail band and reports the mean band beside it
    _, books = _rank_inputs()
    r = batch_log.rank_predict({"timeline": tl, "itl_band": H2_BAND}, books, {"phi": 1.2587}, budget=32768)
    for k in ("A", "Ar", "B", "Bcr"):
        assert r[k]["p90_interactivity"] < r[k]["p90_interactivity_mean_band"] and r[k]["tail_basis"] == "p90"
    assert abs(r["A"]["p90_interactivity"] - A["p90_interactivity"]) < 1e-9
    assert abs(r["Ar"]["p90_interactivity"] / h3_p90 - 1) < 0.01
    res = batch_log.rank({"timeline": tl, "itl_band": H2_BAND}, books, [
        {"id": "S1", "name": "S1", "spec": {"phi": 1.2587}, "discount": False, "node_h": 1.6, "eng_d": 4}],
        served=(0.42, 0.78), budget=32768, solve=False)
    assert "P90 interactivity by the tail band" in batch_log.render_rank(res)


def test_rank_scale_even_and_sums() -> None:
    itl, books = _rank_inputs()
    base = batch_log._rank_base(itl["timeline"])
    assert abs(base["phi"] - 31000.0 / (187000.0 / 8)) < 1e-12
    s = batch_log._rank_scale({"d": -2.0, "phi": 1.0, "rho_x": 0.9}, base, 0.5)
    assert s["d"] == -1.0 and abs(s["phi"] - (base["phi"] + 0.5 * (1.0 - base["phi"]))) < 1e-12 and abs(s["rho_x"] - 0.95) < 1e-12
    ev = batch_log.rank_even(books)
    assert abs(ev["p90"]["bar"] - 72.6 * (1 - 2 * 0.0108)) < 1e-9 and abs(ev["total"]["bar"] - 606000.0 * (1 - 2 * 0.0048)) < 1e-6
    cands = [{"id": "x", "name": "x", "spec": {"d": -2.0}, "discount": True, "node_h": 1.0, "eng_d": 1.0},
             {"id": "y", "name": "y", "spec": {"a": -50.0}, "discount": False, "node_h": 1.0, "eng_d": 0.0},
             {"id": "z", "name": "z", "spec": {"d": 1.0}, "discount": False, "node_h": 1.0, "eng_d": 0.0},
             {"id": "p", "name": "p", "spec": {"phi": 1.1}, "discount": False, "node_h": 1.0, "eng_d": 0.0},
             {"id": "q", "name": "q", "spec": {"phi": 1.2}, "discount": False, "node_h": 1.0, "eng_d": 0.0}]
    res = batch_log.rank(itl, books, cands, (0.4, 0.8), [("xy", ["x", "y"])], budget=32768, solve=False)
    rows = {r["candidate"]["id"]: r for r in res["rows"]}
    assert rows["z"]["rank"] == len(cands) and rows["z"]["gain_lower_ratio"] < 0
    assert set(rows["x"]["predictions"]) == {"mid", "lo", "hi"} and set(rows["y"]["predictions"]) == {"full"}
    sm = res["sums"][0]["by_served"]
    assert sm["lo"]["spec"] == {"d": -0.8, "a": -50.0} and sm["full"]["spec"] == {"d": -2.0, "a": -50.0}
    try:
        batch_log.rank(itl, books, cands, (0.4, 0.8), [("pq", ["p", "q"])], budget=32768, solve=False)
        raise AssertionError("two phi in one sum must be refused")
    except ValueError:
        pass
    solved = batch_log.rank(itl, books, cands[:2], (0.4, 0.8), [("xy", ["x", "y"])], budget=32768)
    one = solved["sums"][0]["by_served"]["full"]
    x = one["predictions"]["Ar"]
    if x["extra_d_for_p90"] not in (None, 0.0):
        spec = dict(one["spec"]) | {"d": one["spec"]["d"] + x["extra_d_for_p90"]}
        pred = batch_log.rank_predict(itl, books, spec, budget=32768)
        assert pred["Ar"]["p90_interactivity"] >= batch_log.rank_even(books)["p90"]["bar"] - 1e-6


def _rank_cli(tmp_path, itl, books, discount=False):
    (tmp_path / "itl.json").write_text(json.dumps(itl))
    (tmp_path / "books.json").write_text(json.dumps(books))
    (tmp_path / "c.json").write_text(json.dumps([{"id": "x", "name": "x", "spec": {"d": -2.0}, "discount": discount,
                                                  "node_h": 1, "eng_d": 1}]))
    return [sys.executable, str(HERE / "batch_log.py"), "rank", "--itl", str(tmp_path / "itl.json"), "--books",
            str(tmp_path / "books.json"), "--candidates", str(tmp_path / "c.json"), "--served", "0.42,0.78",
            "--budget", "32768"]


def test_rank_main_writes_json(tmp_path) -> None:
    itl, books = _rank_inputs()
    cli = _rank_cli(tmp_path, itl, books, discount=True)
    out = subprocess.run(cli + ["--sum", "s=x", "--out-json", str(tmp_path / "r.json")], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    r = json.loads((tmp_path / "r.json").read_text())
    assert r["rows"][0]["rank"] == 1 and "RANK_RULE" in out.stdout and r["sums"][0]["label"] == "s"
    assert r["served"] == [0.42, 0.78] and not r["baseline"]["over_budget"]
    # books made without --steer-fit or without both engines' spreads: refused with the reason, no traceback
    for drop, why in (("steer_fit", "--steer-fit"), ("spread_by_engine", "no --spread for ts, vllm")):
        (tmp_path / "books.json").write_text(json.dumps({k: v for k, v in books.items() if k != drop}))
        bad = subprocess.run(cli, capture_output=True, text=True)
        assert bad.returncode == 2 and why in bad.stderr and "Traceback" not in bad.stderr


def test_analysis_helpers_require_the_same_inputs_as_the_cli() -> None:
    import pytest
    itl, books = _rank_inputs()
    with pytest.raises(TypeError, match="served"):
        batch_log.rank(itl, books, [], budget=32768)
    with pytest.raises(ValueError, match="budget"):
        batch_log.rank(itl, books, [], (0.42, 0.78))
    with pytest.raises(ValueError, match="rungs"):
        batch_log.books({}, {}, {}, {}, "H", "v")
    with pytest.raises(ValueError, match="hold-cost-max-wait"):
        batch_log.hold_replay([], [("c", "cost", 1)], mix_slope_ms=0.001, acceptance=3.5, cost={"weight": 0.16})


def test_rank_cli_requires_and_applies_served_ratios_and_budget(tmp_path) -> None:
    cli = _rank_cli(tmp_path, *_rank_inputs(), discount=True)
    for flag in ("--served", "--budget"):
        i = cli.index(flag)
        bad = subprocess.run(cli[:i] + cli[i + 2:], capture_output=True, text=True)
        assert bad.returncode == 2 and f"required: {flag}" in bad.stderr and not bad.stdout
    cli[cli.index("--served") + 1] = "0.85,0.92"
    cli[cli.index("--budget") + 1] = "8192"
    path = tmp_path / "rank.json"
    subprocess.run(cli + ["--out-json", str(path)], capture_output=True, check=True)
    result = json.loads(path.read_text())
    assert result["baseline"]["over_budget"]
    ratios = result["rows"][0]["served_ratios"]
    assert (ratios["lo"], ratios["hi"]) == (0.85, 0.92)


def _spacing_rows():
    """A hold_replay count row and a time hold's row (RANK_SPACING_KEYS and what rank --spacing reads besides)."""
    c = {"decode_only_between": 16.0, "decode_only_ms_mean": 33.74, "extend_ms_mean": 526.0, "extend_ms_p90": 643.8,
         "ms_per_token": 18.47, "seconds_between": {"mean": 1.066}, "prompt_wait_total_s": 0.554, "prompt_wait_s": 0.5,
         "intervals": 100, "hold_ms": None, "floor": 16}
    h = {"decode_only_between": 17.21, "decode_only_ms_mean": 32.9, "extend_ms_mean": 527.5, "extend_ms_p90": 606.1,
         "ms_per_token": 18.155, "seconds_between": {"mean": 1.0662}, "prompt_wait_total_s": 0.580, "prompt_wait_s": 0.52,
         "intervals": 100, "hold_ms": 1013.93, "floor": 1, "label": "m"}
    return c, h


def test_rank_spacing_reproduces_the_replay_and_adds_the_closed_loop() -> None:
    itl, books = _rank_inputs()
    band = itl["itl_band"]
    c, h = _spacing_rows()
    sp = {"count": {k: c[k] for k in batch_log.RANK_SPACING_KEYS}, "hold": {k: h[k] for k in batch_log.RANK_SPACING_KEYS}}
    r = batch_log.rank_predict(itl, books, {"spacing": sp}, budget=32768)
    # (A) with nothing else: the replay's own pooled ratio and its tail-band (and mean-band) ITL p90 on this band,
    # exactly hold_replay_band's
    hr = batch_log.hold_replay_band({"count": dict(c), "holds": [dict(h)]}, band)
    assert abs(r["A"]["pooled_ms"] - 19.0 * 18.155 / 18.47) < 1e-12
    assert abs(r["A"]["itl_p90_ms"] - hr["holds"][0]["itl_p90_ms_tail"]) < 1e-12
    assert abs(r["A"]["itl_p90_ms_mean_band"] - hr["holds"][0]["itl_p90_ms"]) < 1e-12
    assert abs(r["A"]["p90_interactivity"] - 1e3 / hr["holds"][0]["itl_p90_ms_tail"]) < 1e-12
    # the tail band: the shorter p90 round lowers the ITL p90 more than the mean band does
    assert r["A"]["itl_p90_ms"] < r["A"]["itl_p90_ms_mean_band"] < band["itl_p90_ms"]
    # the closed loop: the faster pooled ms brings more prompt tokens (Bc above B), frees decode rows (Ar below A)
    assert r["Bc"]["rho_x"] > 1 and r["Bc"]["pooled_ms"] > r["B"]["pooled_ms"]
    assert r["Ar"]["rows_d_ms"] < 0 and r["Ar"]["pooled_ms"] < r["A"]["pooled_ms"]
    assert r["A"]["total"] > 496000.0 and r["A"]["spacing"]["pooled_x"] == 18.155 / 18.47
    # the hold sets the interval: at this run's own spacing B follows the load at it (N = (I - M) / d), and the
    # closed loop's extra prompt tokens lengthen the extend pass and take decode-only passes away
    base = batch_log._rank_base(itl["timeline"])
    ri = batch_log.rank_predict(itl, books, {"spacing": sp, "interval_s": base["interval_s"]}, budget=32768)
    assert ri["Bcr"]["M_ms"] > ri["B"]["M_ms"] and ri["Bcr"]["N"] < ri["B"]["N"]
    assert ri["Bcr"]["pooled_ms"] > ri["A"]["pooled_ms"] * 0.99
    # r = 0 (a discount's scale) is no change; a half moves every factor half way
    z = batch_log.rank_predict(itl, books, batch_log._rank_scale({"spacing": sp}, base, 0.0), budget=32768)
    n = batch_log.rank_predict(itl, books, {}, budget=32768)
    for k in ("A", "Ar", "B", "Bc", "Bcr"):
        assert abs(z[k]["pooled_ms"] - n[k]["pooled_ms"]) < 1e-9
        assert abs(z[k]["p90_interactivity"] - n[k]["p90_interactivity"]) < 1e-9
    half = batch_log._spacing_factors(batch_log._rank_scale({"spacing": sp}, base, 0.5)["spacing"])
    assert abs(half["pooled_x"] - (1 + 0.5 * (18.155 / 18.47 - 1))) < 1e-12
    # ranked on Bcr like any cadence change; a row without a key is refused
    cands = [{"id": "s", "name": "s", "spec": {"spacing": sp}, "discount": False, "node_h": 1.0, "eng_d": 1.0}]
    res = batch_log.rank(itl, books, cands, (0.4, 0.8), budget=32768, solve=False)
    assert res["rows"][0]["ranked_on"] == "Bcr"
    assert "spacing candidates (RANK_SPACING_RULE)" in batch_log.render_rank(res)
    bad = {"count": sp["count"], "hold": {k: v for k, v in sp["hold"].items() if k != "extend_ms_p90"}}
    try:
        batch_log.rank_predict(itl, books, {"spacing": bad}, budget=32768)
        raise AssertionError("a hold row without extend_ms_p90 must be refused")
    except ValueError as e:
        assert "extend_ms_p90" in str(e)


def test_spacing_candidate_names_cost_count_and_timed_holds() -> None:
    itl, _ = _rank_inputs()
    c, h = _spacing_rows()
    replay = {"timeline": {"summary": {"carried_view": {"hold_replay": [{"count": c, "holds": [h]}]}}}}
    timed = batch_log.spacing_candidate(itl, replay, "m", "S5", 1.6, 2)
    assert timed["name"] == "time hold m (1013.93 ms @ 1) replayed (spacing)"
    for hold, name in ((None, "count"), ("cost", "cost")):
        h["hold_ms"] = hold
        candidate = batch_log.spacing_candidate(itl, replay, "m", "S5", 1.6, 2)
        assert candidate == dict(timed, name=f"time hold m ({name} @ 1) replayed (spacing)")


def test_rank_main_spacing_from_a_replay(tmp_path) -> None:
    itl, books = _rank_inputs()
    c, h = _spacing_rows()
    cli = _rank_cli(tmp_path, itl, books)
    replay = {"timeline": {"summary": {"carried_view": {"hold_replay": [{"count": c, "holds": [h]}]}}}}
    (tmp_path / "rp.json").write_text(json.dumps(replay))
    out = subprocess.run(cli + ["--spacing", f"S5={tmp_path / 'rp.json'}:m:1.6:2", "--sum", "both=x,S5",
                                "--no-solve", "--out-json", str(tmp_path / "r.json")], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    r = json.loads((tmp_path / "r.json").read_text())
    row = next(x for x in r["rows"] if x["candidate"]["id"] == "S5")
    spec = row["candidate"]["spec"]
    assert abs(spec["interval_s"] - 2400.0 / 2160 * 1.0662 / 1.066) < 1e-12
    assert abs(spec["ttft_s"] - (0.580 - 0.554 + 1.5 / 1e3)) < 1e-12
    assert spec["spacing"]["hold"]["extend_ms_p90"] == 606.1 and set(spec["spacing"]["count"]) == set(batch_log.RANK_SPACING_KEYS)
    assert row["cost"] == 3.6 and row["ranked_on"] == "Bcr" and "spacing candidates" in out.stdout
    assert r["sums"][0]["by_served"]["full"]["spec"]["spacing"] == spec["spacing"]
    # the same candidate from the file prices the same
    (tmp_path / "c2.json").write_text(json.dumps([row["candidate"]]))
    second = cli.copy()
    second[second.index("--candidates") + 1] = str(tmp_path / "c2.json")
    two = subprocess.run(second + ["--no-solve", "--out-json", str(tmp_path / "r2.json")], capture_output=True, text=True)
    assert two.returncode == 0, two.stderr
    r2 = json.loads((tmp_path / "r2.json").read_text())["rows"][0]["predictions"]["full"]["Bcr"]
    assert r2 == row["predictions"]["full"]["Bcr"]
    # no prompt_wait_total_s (a replay without the per-rank queue): the plain prompt wait
    c2, h2 = dict(c), dict(h)
    del c2["prompt_wait_total_s"], h2["prompt_wait_total_s"]
    cand = batch_log.spacing_candidate(itl, {"timeline": {"summary": {"carried_view": {"hold_replay": [
        {"count": c2, "holds": [h2]}]}}}}, "m", "S5", 1.0, 1.0)
    assert abs(cand["spec"]["ttft_s"] - (0.52 - 0.5 + 1.5 / 1e3)) < 1e-12
    for args, why in ((["--spacing", f"S5={tmp_path / 'rp.json'}:nope:1:1"], "0 hold_replay cadences labelled 'nope'"),
                      (["--spacing", f"S5={tmp_path / 'rp.json'}:m:1"], "ID=REPLAY_JSON:LABEL:NODE_H:ENG_D"),
                      (["--spacing", f"S5={tmp_path / 'rp.json'}:m:a:1"], "NODE_H and ENG_D are numbers"),
                      (["--spacing", f"x={tmp_path / 'rp.json'}:m:1:1"], "candidate id x already in --candidates")):
        bad = subprocess.run(cli + args, capture_output=True, text=True)
        assert bad.returncode == 2 and why in bad.stderr and "Traceback" not in bad.stderr, (args, bad.stderr)

def _queue_passes(ext_tr, decode_n, ext_ms=500.0, dec_ms=100.0, rows=10, q_new=10):
    """carried_view-style passes for hold_replay's per-rank queue (QUEUE_REPLAY_RULE): an extend pass per entry of
    ext_tr (each rank's prompt tokens) at ext_ms, each followed (but the last) by decode_n decode-only passes of
    dec_ms; every pass has `rows` decode rows split evenly, every extend pass q_new new rows and no queue."""
    out, t = [], 0.0
    nr = len(ext_tr[0])
    for j, tr in enumerate(ext_tr):
        out.append({"kind": "extend", "ms": ext_ms, "t0": t, "T": sum(tr), "Tmax": max(tr), "R": rows,
                    "Rmax": rows / nr, "n": nr, "Tr": list(tr), "Rr": [rows / nr] * nr, "Q": q_new, "Qw": 0, "Qc": 0})
        t += ext_ms / 1e3
        if j + 1 < len(ext_tr):
            for _ in range(decode_n):
                out.append({"kind": "decode-only", "ms": dec_ms, "t0": t, "T": 0, "Tmax": 0, "R": rows,
                            "Rmax": rows / nr, "n": nr, "Tr": [0] * nr, "Rr": [rows / nr] * nr, "Q": 0, "Qw": 0,
                            "Qc": 0})
                t += dec_ms / 1e3
    return out


def test_hold_replay_balanced_chunk_carries_the_excess_and_keep_bounds_it() -> None:
    """QUEUE_REPLAY_RULE at the count gate: two ranks extend [3000, 1000] every 4 decode-only passes. Recorded (no
    ALPHA) the replay is the record: busiest over mean 1.5, nothing carried. ALPHA 1: each pass's cap is the mean
    chunk, rank 0 runs 2000, 2500, 2750, 2875 and carries 1000, 1500, 1750, 1875; the carried tokens wait one more
    0.9 s interval each, (1000 + 1500 + 1750) x 0.9 / 16000 s token-weighted; the extend pass shortens by the busiest
    slope x (Tmax' - Tmax). With three ranks [9000, 0, 0], KEEP 1 runs every token carried once (cap 5000 < the 6000
    carried): the carry stays 9000 against 14444 without it."""
    ps = _queue_passes([[3000, 1000]] * 5, 4)
    hr = batch_log.hold_replay(ps, [("rec", None, None), ("a1", None, None, 1.0)], floor=4, mix_slope_ms=0.0,
                               acceptance=3.5, cap=200000, max_slope_ms=0.1)
    base, a1 = hr["count"], hr["holds"][1]
    assert hr["holds"][0]["d_ms_per_token"] == 0.0 and base["carry_end"] == 0
    assert abs(base["busiest_over_mean"] - 1.5) < 1e-12 and base["decode_only_between"] == 4
    assert abs(a1["tokens_max_rank_mean"] - 2531.25) < 1e-9 and abs(a1["tokens_plain_mean"] - 3531.25) < 1e-9
    assert abs(a1["busiest_over_mean"] - 2531.25 / (3531.25 / 2)) < 1e-12 and a1["carry_end"] == 1875
    assert abs(a1["carry_wait_s"] - (1000 + 1500 + 1750) * 0.9 / 16000) < 1e-12
    assert abs(a1["extend_ms_mean"] - (500 + 0.1 * (2531.25 - 3000))) < 1e-9 and a1["d_ms_per_token"] < 0
    assert a1["releases"] == {"count": 4} and a1["carrying_share"] == 1.0
    ps3 = _queue_passes([[9000, 0, 0]] * 5, 4)
    hr3 = batch_log.hold_replay(ps3, [("a1", None, None, 1.0), ("a1k1", None, None, 1.0, 1)], floor=4,
                                mix_slope_ms=0.0, acceptance=3.5, cap=300000, max_slope_ms=0.1)
    free, keep = hr3["holds"]
    assert free["carry_end"] == 14444 and keep["carry_end"] == 9000 and keep["keep"] == 1
    assert keep["tokens_max_rank_mean"] == (3000 + 6000 + 9000 + 9000) / 4


def test_fit3_recovers_a_planted_plane() -> None:
    """fit3: y = 7 + 0.002 x1 + 0.01 x2 + 0.05 x3 recovered exactly from a non-degenerate grid; too few points or a
    singular design give None coefficients."""
    xs = [(s, m, r) for s in (1e5, 1.5e5, 2e5) for m in (2e4, 2.6e4, 3.2e4) for r in (200, 400, 600)]
    f = batch_log.fit3([x[0] for x in xs], [x[1] for x in xs], [x[2] for x in xs],
                       [7 + 0.002 * s + 0.01 * m + 0.05 * r for s, m, r in xs])
    assert abs(f["a"] - 7) < 1e-6 and abs(f["b1"] - 0.002) < 1e-9 and abs(f["b2"] - 0.01) < 1e-9
    assert abs(f["b3"] - 0.05) < 1e-9 and f["rms"] < 1e-6 and f["n"] == 27
    assert batch_log.fit3([1, 2], [1, 2], [1, 2], [1, 2])["b1"] is None
    assert batch_log.fit3([1, 2, 3, 4], [2, 4, 6, 8], [0, 1, 0, 1], [1, 2, 3, 4])["a"] is None


def test_hold_replay_balanced_chunk_only_in_light_rounds() -> None:
    """QUEUE_REPLAY_RULE's <TOKENS: two ranks extend [3000, 1000] (4,000 summed tokens) every 4 decode-only passes. A cap
    at ALPHA 1 only below 10,000 summed tokens acts in every pass (the ALPHA 1 replay: rank 0 carries 1,875 at the end);
    only below 5,000 it acts in the first pass alone (2,000 run, 1,000 carried), then the 5,000 the ranks would run is
    not below it and the carry runs; only below 4,000 it never acts, so the replay is the record (busiest over mean 1.5, nothing carried). Each cadence
    has its extend passes' p90 ms."""
    ps = _queue_passes([[3000, 1000]] * 5, 4)
    hr = batch_log.hold_replay(ps, [("a1", None, None, 1.0), ("hi", None, None, 1.0, None, 10000),
                                    ("lo", None, None, 1.0, None, 4000), ("mid", None, None, 1.0, None, 5000)], floor=4, mix_slope_ms=0.0, acceptance=3.5,
                               cap=200000, max_slope_ms=0.1)
    a1, hi, lo, mid = hr["holds"]
    assert a1["carry_end"] == hi["carry_end"] == 1875 and a1["light"] is None and hi["light"] == 10000
    assert mid["carry_end"] == 0 and mid["tokens_max_rank_mean"] == (2000 + 4000 + 3000 + 3000) / 4
    assert abs(hi["busiest_over_mean"] - a1["busiest_over_mean"]) < 1e-12
    assert lo["carry_end"] == 0 and abs(lo["busiest_over_mean"] - 1.5) < 1e-12 and lo["d_ms_per_token"] == 0.0
    assert hr["count"]["extend_ms_p90"] == 500.0 and a1["extend_ms_p90"] < 500.0


def test_hold_replay_cost_rule_releases_by_cost_or_deadline() -> None:
    """vLLM's cost rule (QUEUE_REPLAY_RULE): two balanced ranks fill 10 tokens a ms each toward a 30,000 budget; with
    F 100 ms and a negligible TTFT weight the stall cost 0.5 x D x F x (1 - S / sum B) reaches 0 only when both are
    full, read at the gather of pass 26 (500 + 25 x 100 ms): a cost release after 26 decode-only passes, 1,000 tokens
    a rank carried. A 1 s max wait releases at pass 11 (held 1.0 s), a huge weight at the floor; nnls3 finds a
    planted (F, a, b) and clips a negative intercept."""
    ps = _queue_passes([[15000, 15000]] * 2, 10)
    cost = {"weight": 1e-9, "max_wait_s": 3.0, "model": (100.0, 10.0, 0.0)}
    hr = batch_log.hold_replay(ps, [("cost", "cost", 1)], floor=10, mix_slope_ms=0.001, acceptance=3.5, cap=60000,
                               cost=cost)
    c = hr["holds"][0]
    assert c["releases"] == {"cost": 1} and c["decode_only_between"] == 26 and c["carry_end"] == 2000
    assert abs(c["seconds_between"]["mean"] - 3.1) < 1e-9 and abs(c["held_s_mean"] - 2.5) < 1e-9
    assert hr["cost"]["model"]["source"] == "given" and hr["count"]["decode_only_between"] == 10
    d = batch_log.hold_replay(ps, [("d", "cost", 1)], floor=10, mix_slope_ms=0.001, acceptance=3.5, cap=60000,
                              cost=dict(cost, max_wait_s=1.0))["holds"][0]
    assert d["releases"] == {"deadline": 1} and d["decode_only_between"] == 11
    w = batch_log.hold_replay(ps, [("w", "cost", 1)], floor=10, mix_slope_ms=0.001, acceptance=3.5, cap=60000,
                              cost=dict(cost, weight=1e6))["holds"][0]
    assert w["releases"] == {"cost": 1} and w["decode_only_between"] == 1
    xs = [(m, s) for m in (1.0, 2.0, 3.0, 4.0) for s in (2.0, 5.0, 9.0)]
    f = batch_log.nnls3(xs, [5 + 2 * m + 0.5 * s for m, s in xs])
    assert abs(f["F"] - 5) < 1e-6 and abs(f["a"] - 2) < 1e-6 and abs(f["b"] - 0.5) < 1e-6 and f["rms"] < 1e-6
    g = batch_log.nnls3(xs, [-10 + 30 * m for m, _ in xs])
    assert g["F"] == 0.0 and g["a"] > 0 and g["b"] >= 0.0


def test_itl_budget_hold_replay_per_rank_on_the_cli() -> None:
    """--hold-replay cost and count/ALPHA:KEEP with --hold-max-slope through itl-budget on the itl-budget fixture:
    the per-rank queue is on (QUEUE_REPLAY_RULE in the JSON, its table rendered), the count gate is the record, the
    cost model is the window's fit; a KEEP without ALPHA, an ALPHA below 1 and a zero --hold-mix-slope without
    --hold-max-slope are refused."""
    with tempfile.TemporaryDirectory() as d:
        log, _, t = _itl_budget_fixture(Path(d))
        cmd = [sys.executable, str(HERE / "batch_log.py"), "itl-budget", str(log), "--window", f"{T},{t[18]}",
               "--acceptance", "3.5", "--timeline", "--carried-view", "--hold-floor", "4", "--hold-mix-slope", "0",
               "--hold-max-slope", "100", "--hold-replay", "c=cost@1", "--hold-replay", "b=count/1.0:1",
               "--hold-cost-weight", "0.16", "--hold-cost-max-wait", "3.0"]
        out = json.loads(subprocess.run(cmd + ["--json"], capture_output=True, text=True, check=True).stdout)
        (hr,) = out["timeline"]["summary"]["carried_view"]["hold_replay"]
        assert hr["queue_rule"] == batch_log.QUEUE_REPLAY_RULE and hr["cost"]["model"]["source"] == "window fit"
        assert hr["count"]["carry_end"] == 0 and hr["count"]["decode_only_between"] == 4.0
        c, b = hr["holds"]
        assert (hr["cost"]["weight"], hr["cost"]["max_wait_s"]) == (0.16, 3.0)
        assert c["releases"] == {"cost": 1, "deadline": 1}
        assert c["hold_ms"] == "cost" and b["alpha"] == 1.0 and b["keep"] == 1
        assert "extend_fit_sum_and_max" in out["timeline"]["summary"] and "extend_fit_sum_max_rows" in out["timeline"]["summary"]
        text = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
        assert "per-rank queue (QUEUE_REPLAY_RULE)" in text and "| b (count, floor 4, chunk cap 1 x mean, carried at most 1) |" in text
        lt = json.loads(subprocess.run(cmd + ["--hold-replay", "l=count/1.0<100000000", "--json"], capture_output=True,
                                       text=True, check=True).stdout)["timeline"]["summary"]["carried_view"]["hold_replay"][0]
        assert lt["holds"][2]["light"] == 100000000 and lt["holds"][2]["alpha"] == 1.0
        base = cmd[:cmd.index("--hold-replay")]
        count = base + ["--hold-replay", "b=count/1.0:1"]
        plain = subprocess.run(count + ["--json"], capture_output=True, text=True, check=True)
        assert "cost" not in json.loads(plain.stdout)["timeline"]["summary"]["carried_view"]["hold_replay"][0]
        for extra in ([], ["--hold-cost-weight", "0.16"], ["--hold-cost-max-wait", "3.0"]):
            bad = subprocess.run(count + ["--hold-replay", "c=cost@1", *extra], capture_output=True, text=True)
            assert bad.returncode == 2 and "cost replay needs --hold-cost-weight and --hold-cost-max-wait" in bad.stderr
        for flag in ("--hold-cost-weight", "--hold-cost-max-wait"):
            i = cmd.index(flag)
            bad = subprocess.run(cmd[:i + 1] + ["0"] + cmd[i + 2:], capture_output=True, text=True)
            assert bad.returncode == 2 and "above 0" in bad.stderr
        for bad_args, why in ((["--hold-replay", "x=count:1"], "LABEL=MS"), (["--hold-replay", "x=count/0.5"], "ALPHA >= 1"),
                              (["--hold-replay", "x=count@4:2"], "LABEL=MS"), (["--hold-replay", "x=count<5"], "LABEL=MS"),
                              (["--hold-replay", "x=count/1.2<0"], "TOKENS >= 1")):
            bad = subprocess.run(base + bad_args, capture_output=True, text=True)
            assert bad.returncode == 2 and why in bad.stderr, (bad_args, bad.stderr)
        i = base.index("--hold-max-slope")
        bad = subprocess.run(base[:i] + base[i + 2:] + ["--hold-replay", "x=match"], capture_output=True, text=True)
        assert bad.returncode == 2 and "--hold-mix-slope: each US above 0" in bad.stderr


def test_pool_audit_selection_and_covariance() -> None:
    # y = 2x + 1 with residuals +1, -2, +1 on the three retained observations.
    rows = [(1, 1, 4), (2, 2, 3), (6, 3, 8), (1, 4, 19)]
    f = batch_log._audit_fit(rows, {"a": 1, "b": 2, "n": 3}, 19)
    assert f == {"rows": 10, "retained": 3, "excluded": 1, "retained_mean_ms": 0,
                 "covariance_ms": 0.3, "excluded_ms": 1}


def test_pool_audit_windows_rates_and_replay() -> None:
    # The first token arrives at 1.01. The next two dispatch intervals are 30 and 100 ms.
    passes = [(0, False, 1, 1, 30), (1, True, 2, 2, 100), (1.03, False, 1, 1, 30),
              (1.13, True, 1, 1, 80), (1.16, False, 2, 2, 40)]
    records = [{"osl": 5, "start": 0, "ttft_s": 1.01, "end": 1.25, "icl_ms": [240]},
               {"osl": 1, "start": 0, "ttft_s": .2, "end": .2, "icl_ms": []}]
    fits = {"decode": {"a": 20, "b": 10, "n": 2}, "prompt": {"a": 60, "b": 20, "n": 1}}
    result = batch_log.pool_audit(records, passes, (0, 1.1), (0, 1.25), fits,
                                  {"decode": 60, "prompt": 200}, 1, 2, 2.5)
    assert result["tokens"] == 4 and result["output"] == 6 and result["decode_requests"] == 1
    assert result["profile"]["pooled_ms"] == {"book": 65, "forced": 32.5, "counter": 26, "chunk": 16.25}
    assert result["client"]["row_ms"] == 420 and result["client"]["rows"] == 7
    assert abs(result["decode_in_drain_s"] - .15) < 1e-10
    assert result["forced_replay"]["p90_ms"] == 32.5 and result["chunk_replay"]["p90_ms"] == 7.5
    assert result["forced_replay"]["prompt_ms"] == 100 and result["forced_replay"]["interruptions"] == 1
    records[0].update(end=1.13, icl_ms=[30, 90])
    assert batch_log._audit_replay(records[:1], passes, 2)["p90_ms"] == 32.5
    records[0]["osl"] = 101
    assert batch_log._audit_replay(records[:1], passes, 2)["skipped"] == 1


def test_replay_validation_checks_selection_capacity_and_missing_tail() -> None:
    passes = [(0, False, 1, 1, 10), (1, True, 1, 1, 30)]
    records = [dict(start=t, ttft_s=0, osl=n + 1, itl_ms=x)
               for t, n, x in [(0, 1, 11), (0, 2, 31), (1, 1, 21), (1, 2, 40)]]
    r = batch_log._audit_replay(records, passes, 1, band=(.5, 1), validate=True)
    v = r["validation"]
    assert r["requests"] == 3 and r["skipped"] == 1
    assert v["absolute_sum"] == 21 and v["excess_rows"] == v["excess_rounds"] == 2
    p90 = v["quantiles"].index(.9)
    assert v["actual_ms"][p90] == 29 and v["predicted_ms"][p90] == 28
    assert v["missed_tokens"] == 2 and v["first_miss"] == (2, 2, 1, 1, 40)
    assert v["overlap"] == v["actual_band"] == 2
    assert v["parts_on_actual"] == [.25, 2.5, .75, 22.5]
    assert v["p90_bounds"] == [27, None]
    more = [records[0]] * 9 + records[2:]
    v = batch_log._audit_replay(more, passes, 1, validate=True)["validation"]
    assert v["p90_bounds"] == [10, 30]
    assert v["excess_rows"] == 8 and v["excess_rounds"] == 1


def test_replay_validation_pairs_the_same_requests() -> None:
    import pytest
    passes = [(0, False, 1, 1, 10), (1, True, 1, 1, 30)]
    records = [dict(start=t, ttft_s=0, osl=2, itl_ms=x) for t, x in [(0, 30), (1, 10)]]
    # Identical distributions but reversed request order. The measured upper half saw only decode.
    result = batch_log._audit_replay(records, passes, 1, band=(.5, 1), validate=True)
    check = result.pop("validation")
    assert result == batch_log._audit_replay(records, passes, 1, band=(.5, 1))
    assert check["actual_ms"] == check["predicted_ms"]
    assert check["absolute_sum"] == 40 and check["absolute_p99"] == 20
    assert check["excess_rows"] == check["excess_rounds"] == 0
    assert check["actual_band"] == 1 and check["overlap"] == 0
    assert check["observed_mean_ms"] == 30 and check["parts_on_actual"] == [1, 10, 0, 0]
    assert check["p90_bounds"] == [28, 28]
    for invalid in (None, 0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="positive measured ITLs"):
            batch_log._audit_replay([dict(records[0], itl_ms=invalid)], passes, 1, validate=True)


def test_pool_audit_tokenspeed_validation(tmp_path, capsys) -> None:
    log, export, steps = (tmp_path / name for name in ("server.log", "profile.jsonl", "steps.json"))
    times = [0, .125, .25, .5, .625, .75, .875, 1]
    lines = [batch(T + t, "Mix", 0, new_seq=1, new_token=100 * i, running_req=2) if i % 2
             else batch(T + t, "Decode", 0, running_req=i + 1) for i, t in enumerate(times)]
    log.write_text("".join(lines))
    timeline = batch_log.pass_timeline(batch_log.parse_lines(lines), T, T + 1, acceptance=2, carried=True)
    steps.write_text(json.dumps({"timeline": timeline}))
    export.write_text(json.dumps({
        "metadata": {"request_start_ns": int(T * 1e9), "request_end_ns": int((T + 1) * 1e9)},
        "metrics": {"time_to_first_token": {"value": 125}, "output_sequence_length": {"value": 5},
                    "inter_token_latency": {"value": 218.75}, "inter_chunk_latency": {"value": [875]}}}))
    args = [str(log), "--steps", str(steps), "--aiperf", str(export), "--window", f"{T},{T + 1}",
            "--forced", "2", "--counter", "2", "--band", "0", "1"]
    batch_log.pool_audit_main(args)
    original = json.loads(capsys.readouterr().out)
    assert original["forced_replay"]["p90_ms"] == (125 + 250) / 4
    assert original["chunk_replay"]["p90_ms"] == 125 / 4
    batch_log.pool_audit_main(args + ["--validate-replay"])
    checked = json.loads(capsys.readouterr().out)
    for key in ("forced_replay", "chunk_replay"):
        check = checked[key].pop("validation")
        assert check["absolute_sum"] == 218.75 - original[key]["p90_ms"]
    assert checked == original


def test_replay_prices_close_on_predicted_scores_without_measured_decode_times() -> None:
    def side(d, m, answers):
        passes = [(i, i % 3 == 2, 1, 1, m if i % 3 == 2 else d) for i in range(12)]
        replay = batch_log._audit_replay([{"osl": n + 1, "start": 0, "ttft_s": 0} for n in answers],
                                         passes, 1, band=(0, 1))
        fit = {"covariance_ms": 0., "excluded_ms": 0., "retained_mean_ms": 0.}
        return {"forced_replay": replay, "fits": {"prompt": fit, "decode": fit},
                "profile": {"pooled_ms": {"book": d}}, "client": {"pooled_ms": {"book": d}}}

    def workload(label, n, busy):
        return {"label": label, "session_rule": {"busy_sessions": busy, "cycle_s": 0, "pause_per_request_s": 1},
                "throughput_terms": {"pooled_ms_per_token": None, "ttft_part_s": 1, "input_tokens_mean": 10,
                                     "output_tokens_mean": n + 1, "decode_tokens_per_request": n}}

    book = {"this": "t", "ref": "r", "pieces": {"per_pass": {
        "decode": {"equal_work": 1., "load": 0., "imbalance": 1.},
        "prompt": {"equal_work": 5., "load": 5., "imbalance": 0.}}},
        "rounds": {"t": {"seen": {"LD_ms": 4., "LM_ms": 30.}, "rebuilt_pooled_ms": 4.},
                   "r": {"seen": {"LD_ms": 2., "LM_ms": 20.}, "rebuilt_pooled_ms": 2.}}}
    prices = batch_log.replay_prices(book, {"t": side(4, 30, [3, 5]), "r": side(2, 20, [2, 4])},
                                     {"inputs": [workload("t", 4, 12), workload("r", 3, 10)]})
    assert prices["pooled_ms"]["decode_equal_work"] == 6 / 8
    assert prices["pooled_ms"]["cadence"] == (2 / 8 - 1 / 6) * 18
    # Two sequences cost 38 and 46 ms versus 4 and 26 ms.
    assert abs(sum(prices["pooled_ms"].values()) - (84 / 8 - 30 / 6)) < 1e-10
    assert abs(sum(prices["total"].values()) - (10 * 14 / 8 / 2.015 - 12 * 15 / 8 / 2.042)) < 1e-10
    pt, pr = .9 * 38 / 3 + .1 * 46 / 5, .9 * 26 / 4 + .1 * 4 / 2
    assert abs(sum(prices["p90_ms"].values()) - (pt - pr)) < 1e-10
    assert abs(sum(prices["interactivity"].values()) - (1000 / pr - 1000 / pt)) < 1e-10

    members = {k: dict(seen=book["rounds"][k]["seen"], tests={key: {"pricing": audit["forced_replay"]}})
               for k, key, audit in [("t", "first", side(4, 30, [3, 5])), ("r", "short", side(2, 20, [2, 4]))]}
    for reverse in (False, True):
        result = batch_log.replay_prices({"this": "t", "ref": "r"}, members,
                                         {"inputs": [workload("t", 4, 12), workload("r", 3, 10)]},
                                         allocations={"t": "first", "r": "short"}, reverse_weights=reverse)
        assert result["pooled_ms"]["prompt_duration"] == (1 / 6 if reverse else 2 / 8) * 10
        for key in ("pooled_ms", "p90_ms", "total", "interactivity"):
            assert abs(sum(result[key].values()) - sum(prices[key].values())) < 1e-10


def test_ts_native_result_origin_and_terminal_return(tmp_path, capsys):
    import sqlite3
    from contextlib import closing

    streams = _ts_fixture(tmp_path)
    export = tmp_path / "aiperf/profile_export.jsonl"
    rows = [json.loads(line) for line in export.read_text().splitlines()]
    for row in rows:
        row["metadata"]["phase_index"] = 0
    rows[0]["metadata"]["x_request_id"] = "secondary"
    export.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with closing(sqlite3.connect(tmp_path / "credits")) as db:
        db.execute("create table worker_prefixes(worker primary key)")
        db.execute("update attempts set result_request='secondary' where credit=0")
        db.execute("update exports set request='secondary' where credit=0")
        db.commit()
    for row in streams[tmp_path / "events/control-0-100.jsonl"]:
        if row["event"] == "verify" and row["index"] == 3:
            row["lengths"] = [2]
    assert _ts_run(tmp_path, streams) == 0
    a = json.loads((tmp_path / "requests").read_text().splitlines()[0])
    assert a["client"]["phase_index"] == 0 and a["attempt"]["phase_index"] == 1
    assert a["attempt"]["request"] != a["client"]["x_request_id"] == "secondary"
    assert a["totals"]["returned_2"] == a["model"]["short_terminal"] == 1
    assert a["terminal_return"] == 2 and a["model"]["short_interior"] == 0


def test_link_late_first_content_and_uncredited_tail():
    import pytest

    client = dict(phase="profiling", phase_index=0, credit=5, x_request_id="x", start_ns=100, end_ns=7500000100, end=7.5000001,
                  ttft_s=6.25, osl=3, isl=7, gaps=0, cancelled=False, error=False)
    req = dict(rid="x", client=client, prompt=7, reason="LENGTH", add_ns=150, receive_ns=140, first_result_ns=200,
               last_result_ns=220, finish_ns=220, handed=[2, None],
               totals=dict(rows=2, gen_tokens=12, decode_verified=10, raw=8, after=7, clipped=1,
                           emitted=3, decode_no_handoff_after=4, decode_missing_emitted=1, prompt=7))
    a = dict(request="x", result_request="x", response_id="x", cancelled=0, content_count=1, partial=0, included=1,
             disposition="counted")
    clock = dict(clocks=dict(start=10, first_chunk=300, first=6250000010, last=6250000010, receive=7500000020), delays_ns={},
                 gates={}, chunks=2, messages=3, phase="profiling", credit=5, raw_phase_index=0, start_ns=100, usage=3, received_during="grace")
    windows = [("warmup", 1, 10), ("sending", 11, 7000000000)]
    work, times, _ = batch_log._link_work(req, "vllm", 6)
    assert batch_log._link_delivery(req, work, times, a, client, clock, windows) == "drain"
    assert work["advancing"] == 1 and work["lost"] == 4 and work["fewer"] == 1
    assert clock["delays_ns"]["service_to_first"] == 6249999900
    assert clock["delays_ns"]["first_to_export_first"] == 0
    with pytest.raises(ValueError, match="wrong raw phase"):
        batch_log._link_delivery(req, work, times, a, client, dict(clock, raw_phase_index=None), windows)
    with pytest.raises(ValueError, match="unidentified"):
        batch_log._link_delivery(dict(req, client=None), work, times, None, None, None, windows)
    # A credit record without lifecycle timing is refused by name, not by a TypeError (r8-kit's link-only fixtures).
    with pytest.raises(ValueError, match="lacks received_during"):
        batch_log._link_delivery(req, work, times, a, client, dict(clock, received_during=None), windows)
    with pytest.raises(ValueError, match="incomplete vLLM"):
        batch_log._link_work(dict(req, totals=dict(req["totals"], after=8)), "vllm", 6)


def test_service_prices_unmatched_rows_and_load_response():
    def row(rows, ms, prompt=0):
        return dict(kind="M" if prompt else "D", active=1, G=rows, gm=rows, P=prompt, pm=prompt, ms=ms)
    hours = {"a": [row(2, 12), row(1, 6), row(2, 15, 1), row(2, None)],
             "b": [row(2, 9), row(2, 13, 1)]}
    rt = {"inputs": [dict(label=k, num_gpus=1, total_tput_per_gpu=100 + i, intvty_p90=50 + i,
                          session_rule=dict(busy_sessions=5, cycle_s=1, pause_per_request_s=0),
                          throughput_terms=dict(pooled_ms_per_token=6, ttft_part_s=.4, input_tokens_mean=10,
                                                output_tokens_mean=101, decode_tokens_per_request=100))
                     for i, k in enumerate(hours)]}
    result = batch_log.service_prices(hours, ["b"], rt, 1, 2)
    assert result["support"]["D"]["a"]["row_ms"] == {"a": 24, "b": 18}
    pair, = result["pairs"]
    assert pair["decode_ms"] == .6 and pair["mixed_ms"] == 0
    assert pair["fixed"] == pair["both"]
    for samples in hours.values():
        for r in samples:
            r.update(g=(r["G"],), p=(r["P"],))
    detail = batch_log.service_prices(hours, ["b"], rt, 1, 2, detail=True)
    assert detail["pairs"][0]["shared_response"] == pair["fixed"]
    assert detail["support"]["D"]["a"]["rank_g"] == [2]
    assert detail["support"]["M"]["a"]["rounds"] == 0
    detail = batch_log.service_prices(hours, ["b"], rt, 1, 2, detail=True, mixed_minimum=1)
    assert detail["pairs"][0]["shared_response"] == pair["responsive"]
    assert detail["support"]["M"]["b"]["rank_p"] == [1]
    assert abs(pair["responsive"]["gain"][0] - (100/.88 - 100)) < 1e-10
    assert abs(pair["fixed"]["residual"][1] - (51 - 50/.9)) < 1e-10


def test_service_prices_reject_different_rank_vectors():
    def row(g, ms):
        return dict(kind="D", active=3, g=g, p=(0, 0, 0), G=sum(g), gm=max(g), P=0, pm=0, ms=ms)
    hours = {"a": [row((4, 2, 2), 10)], "b": [row((4, 1, 3), 5)]}
    rt = {"inputs": [dict(label=k, num_gpus=3, total_tput_per_gpu=100, intvty_p90=50,
                          session_rule=dict(busy_sessions=5, cycle_s=1, pause_per_request_s=0),
                          throughput_terms=dict(pooled_ms_per_token=6, ttft_part_s=.4, input_tokens_mean=10,
                                                output_tokens_mean=101, decode_tokens_per_request=100))
                     for k in hours]}
    assert batch_log.service_prices(hours, ["b"], rt, 3, 2)["pairs"][0]["decode_ms"] == 2.5
    strict = batch_log.service_prices(hours, ["b"], rt, 3, 2, rank_vectors=True)
    assert strict["support"]["D"]["a"]["covered"] == strict["pairs"][0]["decode_ms"] == 0
    hours["b"] = [row((2, 4, 2), 5)]
    assert batch_log.service_prices(hours, ["b"], rt, 3, 2, rank_vectors=True)["pairs"][0]["decode_ms"] == 2.5
