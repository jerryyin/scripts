#!/usr/bin/env python3
"""CPU tests for batch_log.py, on synthetic logs from log_fixtures.py (run with pytest or directly)."""

from __future__ import annotations

import datetime
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import batch_log  # noqa: E402
from log_fixtures import batch, finish, finish_acc, lockstep_engine_log, ts  # noqa: E402

T = 1_800_000_000.0  # 2027-01-15T08:00:00Z, a whole second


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
    import json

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
    import json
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
    import json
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
    import json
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


def test_acceptance_by_rid_from_both_finish_line_forms() -> None:
    """One reader for both forms: Accept_num_tokens_avg (0 included: no verify step) and RequestStats acc_len (None
    without speculative decoding gives no value)."""
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "server.log"
        log.write_text(finish_acc(T, "r1", 4.5) + finish(T + 1, "r2", 10, 0, acc=3.25) + finish(T + 2, "r3", 10, 0)
                       + finish_acc(T + 3, "r4", 0))
        assert batch_log.acceptance_by_rid([str(log)]) == {"r1": 4.5, "r2": 3.25, "r4": 0.0}


def engine_log(seed: int = 7, rounds: int = 6000) -> list[str]:
    """One rank as the engine logs it: every round counted, a Prefill line per prefill round, a Decode line
    only on a decode round whose count is a multiple of 40; prefill round = 60 ms + 20 ms/request
    + 25 us/new token + 100 ns/cached token, decode round = 30 ms."""
    import random
    rng = random.Random(seed)
    t, lines = T, []
    for step in range(1, rounds + 1):
        if rng.random() < 0.15:
            seq = rng.choice([1, 1, 1, 2, 3])
            tok = rng.choice([200, 900, 2500, 4000, 8192])
            cached = rng.choice([0, 0, 40_000, 120_000])
            lines.append(batch(t, "Prefill", 0, new_seq=seq, new_token=tok, cached_token=cached, running_req=10))
            t += 0.060 + 0.020 * seq + 25e-6 * tok + 100e-9 * cached
        else:
            if step % 40 == 0:
                lines.append(batch(t, "Decode", 0, running_req=10))
            t += 0.030
    return lines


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


def _check_lockstep(interval: int) -> None:
    lines, truth = lockstep_engine_log(T, rounds=8000, interval=interval)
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
    the round opening the interval being a peer's prefill round when one ran in it."""
    _check_lockstep(1)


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


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
