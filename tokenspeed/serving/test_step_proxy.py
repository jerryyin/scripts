#!/usr/bin/env python3
"""CPU tests for step_proxy.py: the estimate formula on a worked example, the plan, the composition rule and the
measurement on synthetic batch lines, and the driver end to end against a fake attention-DP server that writes
batch lines (run with pytest or directly)."""

from __future__ import annotations

import hashlib
import http.server
import json
import math
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import batch_log  # noqa: E402
import step_proxy  # noqa: E402
from log_fixtures import batch, ts  # noqa: E402

SPEC = HERE / "fixtures" / "step-proxy" / "provisional-dep8-spec.json"
T = 1_800_000_000.0


def test_estimate_worked_example() -> None:
    """Mix (share 0.806) 1.25x faster, decode-b73 (0.139) 1.10x faster, decode-b9 untouched:
    saved = 0.806 x (1 - 1/1.25) + 0.139 x (1 - 1/1.1) = 0.1612 + 0.0126364 = 0.1738364; x = 1 / (1 - saved)."""
    spec = step_proxy.load_spec(SPEC)
    res = step_proxy.estimate(spec, {"mix-d87-c128k": 1.25, "decode-b73-c132k": 1.10})
    assert math.isclose(res["terms"]["mix-d87-c128k"], 0.1612)
    assert math.isclose(res["terms"]["decode-b73-c132k"], 0.139 * (1 - 1 / 1.1))
    assert math.isclose(res["saved_share"], 0.17383636363636364)
    assert math.isclose(res["throughput_ratio"], 1.2104140, rel_tol=1e-7)
    # touching only the decode kind: 1 / (1 - 0.0126364)
    only = step_proxy.estimate(spec, {"mix-d87-c128k": 1.25, "decode-b73-c132k": 1.10}, ["decode-b73-c132k"])
    assert math.isclose(only["throughput_ratio"], 1 / (1 - 0.139 * (1 - 1 / 1.1)))
    # a kind made 2x slower counts against the fix
    slow = step_proxy.estimate(spec, {"decode-b9-c96k": 0.5})
    assert math.isclose(slow["throughput_ratio"], 1 / (1 + 0.039))


def write_result(path, steps):
    path.write_text(json.dumps({"kinds": {k: {"step_ms": {"median": v}} for k, v in steps.items()}}))
    return str(path)


def test_estimate_from_runs_and_range(tmp_path) -> None:
    spec = step_proxy.load_spec(SPEC)
    before = [write_result(tmp_path / "b1.json", {"mix-d87-c128k": 150.0, "decode-b73-c132k": 90.0}),
              write_result(tmp_path / "b2.json", {"mix-d87-c128k": 160.0, "decode-b73-c132k": 94.0})]
    after = [write_result(tmp_path / "a1.json", {"mix-d87-c128k": 120.0, "decode-b73-c132k": 90.0}),
             write_result(tmp_path / "a2.json", {"mix-d87-c128k": 124.0, "decode-b73-c132k": 94.0})]
    res = step_proxy.estimate_from_runs(spec, before, after, ["mix-d87-c128k"])
    s = 155.0 / 122.0
    assert math.isclose(res["speedups"]["mix-d87-c128k"], s)
    assert math.isclose(res["throughput_ratio"], 1 / (1 - 0.806 * (1 - 1 / s)))
    lo, hi = res["range"]
    assert math.isclose(lo, 1 / (1 - 0.806 * (1 - 124.0 / 150.0)))
    assert math.isclose(hi, 1 / (1 - 0.806 * (1 - 120.0 / 160.0)))
    out = subprocess.run([sys.executable, str(HERE / "step_proxy.py"), "estimate", "--spec", str(SPEC),
                          "--speedup", "mix-d87-c128k=1.25", "--speedup", "decode-b73-c132k=1.10"],
                         capture_output=True, text=True, check=True).stdout
    assert "x1.2104" in out


def test_estimate_against_the_spec_side(tmp_path) -> None:
    """--before spec: each kind's before time is the spec's measured median, so a proxy run that is exactly the
    spec estimates x1, and one 10 % faster on every kind estimates 1 / (1 - covered share x (1 - 1/1.1)) above 1."""
    spec = json.loads(SPEC.read_text())
    run = {"kinds": {k["name"]: {"step_ms": {"median": k["measured_step_ms"]["median"]}} for k in spec["kinds"]}}
    p = tmp_path / "run.json"
    p.write_text(json.dumps(run))
    assert abs(step_proxy.estimate_from_runs(spec, ["spec"], [str(p)])["throughput_ratio"] - 1.0) < 1e-12
    for k in run["kinds"].values():
        k["step_ms"]["median"] /= 1.1
    p.write_text(json.dumps(run))
    cov = sum(k["share_of_rank_time"] for k in spec["kinds"])
    got = step_proxy.estimate_from_runs(spec, ["spec"], [str(p)])["throughput_ratio"]
    assert abs(got - 1 / (1 - cov * (1 - 1 / 1.1))) < 1e-9


def test_estimate_merge_gives_a_small_kind_its_parents_speedup(tmp_path) -> None:
    spec = json.loads(SPEC.read_text())
    big, small = spec["kinds"][0]["name"], spec["kinds"][2]["name"]
    for side, ms in (("b", 150.0), ("a", 100.0)):
        (tmp_path / f"{side}.json").write_text(json.dumps({"kinds": {big: {"step_ms": {"median": ms}}}}))
    res = step_proxy.estimate_from_runs(spec, [str(tmp_path / "b.json")], [str(tmp_path / "a.json")],
                                        merge={small: big})
    shares = {k["name"]: k["share_of_rank_time"] for k in spec["kinds"]}
    want = 1 / (1 - (shares[big] + shares[small]) * (1 - 1 / 1.5))
    assert abs(res["throughput_ratio"] - want) < 1e-12 and res["merged"] == {small: big}
    assert res["speedups"][small] == 1.5
    import pytest
    with pytest.raises(SystemExit):
        step_proxy.estimate_from_runs(spec, [str(tmp_path / "b.json")], [str(tmp_path / "a.json")],
                                      merge={big: "nope"})


def test_plan_groups_kinds_by_context_and_counts_the_fill() -> None:
    p = step_proxy.plan(step_proxy.load_spec(SPEC))
    assert [(g["decode_requests_per_rank"], g["context_tokens"], g["kinds"]) for g in p["groups"]] == [
        (87, 128000, ["mix-d87-c128k", "decode-b73-c132k"]), (9, 96000, ["decode-b9-c96k"])]
    assert p["streams"]["mix-d87-c128k"] == {"prompt_tokens": 115000, "prefix_tokens": 109250,
                                             "suffix_tokens": 5750, "chunk_prompt_tokens": 2038}
    assert p["fill_prompt_tokens_per_rank"] == 87 * 128000 + 9 * 96000 + 109250
    # a tighter context tolerance splits the decode-b73 kind into its own group
    assert len(step_proxy.plan(step_proxy.load_spec(SPEC), context_tol=0.02)["groups"]) == 3


def test_scale_keeps_per_rank_values(tmp_path) -> None:
    out = tmp_path / "dp4.json"
    subprocess.run([sys.executable, str(HERE / "step_proxy.py"), "scale", str(SPEC), "--dp", "4", "--ep", "4",
                    "--gpus", "4", "--out", str(out)], check=True)
    s = step_proxy.load_spec(out)
    assert s["layout"] == {"dp": 4, "ep": 4, "gpus": 4}
    assert s["scaled_from"]["layout"] == {"dp": 8, "ep": 8, "gpus": 8}
    assert s["kinds"] == step_proxy.load_spec(SPEC)["kinds"]


PROFILE_MIX = [105, 96, 91, 86, 81, 75, 68, 56]   # DEP8 C=1024 mix-d70-99's ranks, busiest first
PROFILE_DEC = [96, 88, 82, 77, 72, 68, 60, 51]    # and dec-g128's


def per_rank_spec():
    spec = step_proxy.load_spec(SPEC)
    spec["kinds"][0]["decode_requests_by_rank"] = PROFILE_MIX
    spec["kinds"][1]["decode_requests_by_rank"] = PROFILE_DEC
    return step_proxy.check_spec(spec)


def test_per_rank_composition_plan_target_and_time() -> None:
    """A lockstep round lasts as long as its busiest rank: decode_requests_by_rank puts entry i on rank i, a group holds
    per rank its largest kind's requests, the fill is bounded by the busiest rank, and a mixed rank's prompt target is
    the round's budget less its own verify rows."""
    spec = per_rank_spec()
    p = step_proxy.plan(spec, fill_tokens_per_s=25000.0)
    g0, g1 = p["groups"]
    assert g0["decode_requests_by_rank"] == PROFILE_MIX and g0["decode_requests_per_rank"] == 105
    assert g1["decode_requests_by_rank"] == [9] * 8
    assert p["fill_prompt_tokens_per_rank"] == 105 * 128000 + 9 * 96000 + 109250
    assert p["fill_prompt_tokens_total"] == sum(PROFILE_MIX) * 128000 + 8 * (9 * 96000 + 109250)
    assert [o["decode_requests_by_rank"] for o in p["order"]][:2] == [PROFILE_MIX, PROFILE_DEC]
    te = p["time_estimate"]
    # mix: 200 x 156.5 ms = 31.3 s hold + 5 x 156.5 ms; the decode kinds hold the 20 s minimum
    assert math.isclose(te["kinds"]["mix-d87-c128k"]["hold_s"], 31.3) and te["kinds"]["decode-b9-c96k"]["hold_s"] == 20.0
    assert math.isclose(te["kinds_s"], 31.3 + 20 + 20 + 5 * (0.1565 + 0.0938 + 0.0646))
    assert math.isclose(te["fill_s"], p["fill_prompt_tokens_per_rank"] / 25000.0)
    assert step_proxy.plan(step_proxy.load_spec(SPEC))["time_estimate"]["fill_s"] is None  # no rate in that spec
    t = step_proxy.kind_target(spec["kinds"][0], 8, 6)
    assert t["decode_rows_by_rank"] == PROFILE_MIX
    assert t["prompt_tokens_by_rank"][0] == 2038 + 6 * 87 - 6 * 105 and t["prompt_tokens_by_rank"][7] == 2560 - 6 * 56
    row = {"rank": 0, "kind": "Mix", "step_ms": 150.0, "decode_rows": 105, "prompt_tokens": 1930,
           "peer_kinds": {"Mix": 7}}
    assert step_proxy.round_matches(row, t, 8) == (True, "matched")
    assert step_proxy.round_matches(dict(row, rank=7), t, 8) == (False, "decode-rows")
    assert step_proxy.round_matches(dict(row, rank=7, decode_rows=56, prompt_tokens=2224), t, 8) == (True, "matched")
    # without nranks (or without a profile) every rank gets decode_requests_per_rank
    assert step_proxy.kind_target(spec["kinds"][2], 8)["decode_rows_by_rank"] == [9] * 8


def test_plan_under_the_prefill_gate_counts_one_round_in_n_plus_one() -> None:
    """plan --prefill-gate --gate-interval N (GATE_ESTIMATE_RULE): a mixed kind's matched round comes with N rounds the
    gate holds decode-only, timed at the nearest decode kind's step (decode-b73: 73 requests, 132k context, against
    the mix's 87 and 128k), so mix-d87's cycle at gate 16 is 156.5 + 16 x 93.8 = 1657.3 ms: hold 200 cycles = 331.46 s
    (90 s cap by default), establish 5 cycles; decode kinds are not gated. r2c-ref-prep: plan said 112 s for a kind
    whose 200 matched rounds took about 242 s under gate 16. Without the options the plan is unchanged."""
    spec = step_proxy.load_spec(SPEC)
    plain = step_proxy.plan(spec)
    assert step_proxy.plan(spec, gate_interval=None) == plain and "prefill_gate" not in plain["time_estimate"]
    assert all("gate" not in v for v in plain["time_estimate"]["kinds"].values())
    assert step_proxy.gate_held_step(spec, spec["kinds"][0]) == (93.8, "decode-b73-c132k")
    gated = step_proxy.plan(spec, max_hold_s=600.0, gate_interval=16)["time_estimate"]
    mix = gated["kinds"]["mix-d87-c128k"]
    assert math.isclose(mix["gate"]["cycle_ms"], 156.5 + 16 * 93.8) and mix["gate"]["rounds_per_matched_round"] == 17
    assert math.isclose(mix["hold_s"], 200 * 1.6573) and math.isclose(mix["establish_s"], 5 * 1.6573)
    assert mix["gate"]["held_step_from"] == "decode-b73-c132k" and mix["gate"]["matched_rounds_at_max_hold"] == 362
    assert gated["kinds"]["decode-b73-c132k"] == plain["time_estimate"]["kinds"]["decode-b73-c132k"]
    assert gated["prefill_gate"]["interval"] == 16 and gated["max_hold_s"] == 600.0
    assert step_proxy.plan(spec, gate_interval=16)["time_estimate"]["kinds"]["mix-d87-c128k"]["hold_s"] == 90.0
    # --gate-held-step-ms: held rounds at the mix's own step, (N + 1) x its hold
    own = step_proxy.plan(spec, max_hold_s=6000.0, gate_interval=16, held_step_ms=156.5)["time_estimate"]
    assert math.isclose(own["kinds"]["mix-d87-c128k"]["hold_s"], 17 * 31.3)
    # N = 0: every round extends, the times are the ungated ones
    zero = step_proxy.plan(spec, gate_interval=0)["time_estimate"]["kinds"]["mix-d87-c128k"]
    assert math.isclose(zero["hold_s"], plain["time_estimate"]["kinds"]["mix-d87-c128k"]["hold_s"])
    # a spec without a decode kind with a step: the kind's own step
    alone = json.loads(json.dumps(spec))
    alone["kinds"] = [k for k in alone["kinds"] if k["type"] != "decode"]
    assert step_proxy.gate_held_step(alone, alone["kinds"][0]) == (156.5, "mix-d87-c128k")
    run = lambda *words: subprocess.run([sys.executable, str(HERE / "step_proxy.py"), "plan", str(SPEC), *words],  # noqa: E731
                                        capture_output=True, text=True)
    cli = run("--prefill-gate", "--gate-interval", "16", "--max-hold-seconds", "600")
    assert cli.returncode == 0, cli.stderr
    assert json.loads(cli.stdout)["time_estimate"] == gated
    assert run().stdout == json.dumps(plain, indent=1) + "\n"
    for words in (("--prefill-gate",), ("--gate-interval", "16"), ("--gate-held-step-ms", "30"),
                  ("--prefill-gate", "--gate-interval", "-1")):
        bad = run(*words)
        assert bad.returncode == 2, words


def test_scale_resamples_the_rank_profile_and_check_spec_refuses_a_bad_one(tmp_path) -> None:
    src, out = tmp_path / "dep8.json", tmp_path / "dp4.json"
    src.write_text(json.dumps(per_rank_spec()))
    subprocess.run([sys.executable, str(HERE / "step_proxy.py"), "scale", str(src), "--dp", "4", "--ep", "4",
                    "--gpus", "4", "--out", str(out)], check=True)
    s = step_proxy.load_spec(out)
    # positions 0, 7/3, 14/3, 7 of the DEP8 profile
    assert s["kinds"][0]["decode_requests_by_rank"] == [105, 89.3, 77.0, 56]
    assert step_proxy.plan(s)["groups"][0]["decode_requests_by_rank"] == [105, 89, 77, 56]
    for bad in (PROFILE_MIX[:4], list(reversed(PROFILE_MIX)), PROFILE_MIX[:7] + [0]):
        spec = step_proxy.load_spec(SPEC)
        spec["kinds"][0]["decode_requests_by_rank"] = bad
        try:
            step_proxy.check_spec(spec)
        except SystemExit as e:
            assert "decode_requests_by_rank" in str(e) or "at least 1" in str(e)
        else:
            raise AssertionError(f"profile {bad} accepted")
    spec = per_rank_spec()
    spec["layout"] = {"dp": 4, "ep": 4, "gpus": 4}
    try:
        step_proxy.kind_target(spec["kinds"][0], 4)
    except SystemExit as e:
        assert "scale" in str(e)
    else:
        raise AssertionError("an 8-rank profile accepted on 4 ranks")


def test_scale_uniform_and_kinds(tmp_path) -> None:
    """scale --uniform: no rank profile, every rank at decode_requests_per_rank; --kinds keeps the named kinds."""
    spec = json.loads(SPEC.read_text())
    spec["kinds"][0]["decode_requests_by_rank"] = [9, 9, 8, 8, 8, 8, 7, 7][:int(spec["layout"]["dp"])]
    names = [k["name"] for k in spec["kinds"]]
    out = step_proxy.scale_spec(spec, 8, 8, 8, uniform=True, kinds=names[:2])
    assert [k["name"] for k in out["kinds"]] == names[:2]
    assert all("decode_requests_by_rank" not in k for k in out["kinds"])
    k0 = out["kinds"][0]
    assert step_proxy.kind_decode_by_rank(k0, 8) == [int(round(k0["decode_requests_per_rank"]))] * 8
    assert "uniform" in out["scaled_from"]["rule"] and out["kinds"][0]["share_of_rank_time"] == spec["kinds"][0][
        "share_of_rank_time"]
    sp = tmp_path / "s.json"
    sp.write_text(json.dumps(spec))
    o = tmp_path / "u.json"
    assert step_proxy.main(["scale", str(sp), "--dp", "8", "--ep", "8", "--gpus", "8", "--out", str(o), "--uniform",
                            "--kinds", names[0]]) == 0
    assert [k["name"] for k in json.loads(o.read_text())["kinds"]] == names[:1]
    import pytest
    with pytest.raises(SystemExit):
        step_proxy.scale_spec(spec, 8, 8, 8, kinds=["nope"])


def test_check_spec_refuses_missing_keys() -> None:
    spec = step_proxy.load_spec(SPEC)
    del spec["kinds"][0]["prefill_prefix_hit_share"]
    try:
        step_proxy.check_spec(spec)
    except SystemExit as e:
        assert "prefill_prefix_hit_share" in str(e)
    else:
        raise AssertionError("missing kind key accepted")


def test_plan_refuses_a_kind_without_a_prompt_length(tmp_path) -> None:
    """A spec written without request spans and without --step-kinds-finished-fallback has a mixed kind with null
    prefill_prompt_tokens and prefill_prefix_hit_share: plan (and drive, which plans) refuses it naming the flag,
    instead of a TypeError at round(None); measure, estimate and scale still read it (shares and step times only)."""
    spec = json.loads(SPEC.read_text())
    spec["kinds"][0]["prefill_prompt_tokens"] = None
    spec["kinds"][0]["prefill_prefix_hit_share"] = None
    assert step_proxy.kinds_without_prompt(spec) == ["mix-d87-c128k"]
    assert step_proxy.kinds_without_prompt(step_proxy.load_spec(SPEC)) == []
    path = tmp_path / "spanless.json"
    path.write_text(json.dumps(spec))
    loaded = step_proxy.load_spec(path)
    try:
        step_proxy.plan(loaded)
    except SystemExit as e:
        assert "mix-d87-c128k" in str(e) and "--step-kinds-finished-fallback" in str(e)
    else:
        raise AssertionError("a mixed kind without a prompt length planned")
    assert math.isclose(step_proxy.estimate(loaded, {"mix-d87-c128k": 1.25})["throughput_ratio"], 1 / (1 - 0.1612))
    out = subprocess.run([sys.executable, str(HERE / "step_proxy.py"), "plan", str(path)], capture_output=True,
                         text=True)
    assert out.returncode == 1 and "--step-kinds-finished-fallback" in out.stderr and "Traceback" not in out.stderr


def lockstep_lines():
    """Two ranks: 30 Mix rounds (87 decode rows + a 2,038-token chunk, 150 ms; round 10 has only 60 decode rows on
    rank 1, round 20 a Mix line on rank 0 only), then 40 decode-only rounds (73 rows, 130k context, 90 ms; rank 1
    prefills in round 15 of them). Lines are written at dispatch, one round ahead as TokenSpeed's overlap scheduler
    runs (batch_log.ROUND_LAG): the gap after a round's line is the previous round's time, so the gap after the first
    Decode line is the last Mix round's 150 ms."""
    lines, t = [], T
    for i in range(30):
        for r in range(2):
            if i == 20 and r == 1:
                lines.append(batch(t + 0.001, "Decode", r, running_req=87, seq=128000.0))
                continue
            rows = 60 if (i == 10 and r == 1) else 87
            lines.append(batch(t + 0.001 * r, "Mix", r, new_seq=1, new_token=2038 + 6 * rows, running_req=rows + 1,
                               cached_token=109000 if i % 3 == 0 else 0))
        t += 0.150
    mix_end = t
    for i in range(40):
        for r in range(2):
            if i == 15 and r == 1:
                lines.append(batch(t + 0.001, "Prefill", r, new_seq=1, new_token=500, running_req=74))
                continue
            lines.append(batch(t + 0.001 * r, "Decode", r, running_req=73, seq=130000.0 + i))
        t += 0.150 if i == 0 else 0.090
    return lines, mix_end, t


def test_round_rows_and_measure_attribute_rounds_to_kinds(tmp_path) -> None:
    lines, mix_end, end = lockstep_lines()
    events = batch_log.parse_lines(lines)
    rows = batch_log.round_rows(events, T, mix_end, verify_rows=6)
    r0 = [r for r in rows if r["rank"] == 0]
    assert r0[0]["kind"] == "Mix" and r0[0]["decode_rows"] == 87 and r0[0]["prompt_tokens"] == 2038
    # lag 1: every Mix round is 150 ms, the last one too (timed by the Decode lines after the window)
    assert math.isclose(r0[0]["step_ms"], 150.0, abs_tol=1e-3) and math.isclose(r0[-1]["step_ms"], 150.0, abs_tol=1e-3)
    assert r0[0]["peer_kinds"] == {"Prefill": 0, "Mix": 1, "Decode": 0}
    # lag 0 gives the first Decode round the last Mix round's time
    d0 = [r for r in batch_log.round_rows(events, mix_end, mix_end + 1, 6, lag=0) if r["rank"] == 0]
    assert math.isclose(d0[0]["step_ms"], 150.0, abs_tol=1e-3) and math.isclose(d0[1]["step_ms"], 90.0, abs_tol=1e-3)
    spec = step_proxy.load_spec(SPEC)
    phases = {"ranks": [0, 1], "phases": [
        {"name": "kind:mix-d87-c128k", "type": "kind", "kind": "mix-d87-c128k", "group": "g0",
         "start_utc": ts(T), "end_utc": ts(mix_end)},
        {"name": "kind:decode-b73-c132k", "type": "kind", "kind": "decode-b73-c132k", "group": "g0",
         "start_utc": ts(mix_end), "end_utc": ts(end)}]}
    res = step_proxy.measure(spec, None, phases, events=events)
    mix = res["kinds"]["mix-d87-c128k"]
    # 30 timed rounds a rank (lag 1); rank 1's round 10 (60 rows) and round 20 (a Decode line on rank 1, so rank
    # 0's Mix line has no lockstep peer) fail
    assert res["round_lag"] == 1
    assert mix["rounds"] == 60 and mix["matched_rounds"] == 57 and mix["min_matched_rounds_per_rank"] == 28
    assert mix["reasons"] == {"matched": 57, "decode-rows": 1, "peers-not-lockstep": 1, "line-Decode": 1}
    assert math.isclose(mix["step_ms"]["median"], 150.0, abs_tol=0.01)
    dec = res["kinds"]["decode-b73-c132k"]
    # 38 timed rounds a rank (the log's last two have no round after the next); rank 0's decode round 15 runs beside
    # rank 1's Prefill line (peer-extend); rank 1's is a Prefill line; every matched round is 90 ms
    assert dec["rounds"] == 76 and dec["reasons"] == {"matched": 74, "peer-extend": 1, "line-Prefill": 1}
    assert math.isclose(dec["step_ms"]["median"], 90.0, abs_tol=0.01)
    assert math.isclose(dec["step_ms"]["p90"], 90.0, abs_tol=0.01) and math.isclose(dec["step_ms"]["mean"], 90.0, abs_tol=0.01)
    # at lag 0 the first decode round carries the last Mix round's 150 ms
    lag0 = step_proxy.measure(spec, None, phases, events=events, lag=0)
    assert lag0["round_lag"] == 0 and lag0["kinds"]["decode-b73-c132k"]["rounds"] == 78
    assert max(r["step_ms"] for r in batch_log.round_rows(events, mix_end, end, 6, lag=0) if r["step_ms"]) > 149.9
    assert dec["composition"]["context_tokens"]["median"] > 130000
    # measure --window: the same Mix window given explicitly times the same rounds
    wp = step_proxy.window_phases(dict(spec, layout={"dp": 2, "ep": 2, "gpus": 2}), [f"mix-d87-c128k={ts(T)},{ts(mix_end)}"])
    assert step_proxy.measure(spec, None, wp, events=events)["kinds"]["mix-d87-c128k"]["matched_rounds"] == 57
    assert res["wall"]["proxy_total"]["seconds"] == end - T or math.isclose(res["wall"]["proxy_total"]["seconds"],
                                                                            end - T, abs_tol=1e-5)
    assert "| mix-d87-c128k | mixed |" in step_proxy.render_result(res)


# ------------------------------------------------------------------------- the driver against a fake server

class FakeEngine:
    """An attention-DP server as the driver sees it: /v1/completions routed by a hash of X-Correlation-ID, a
    per-rank prefix cache of whole prompts, chunked prefill of CHUNK tokens a round less VERIFY per decoding
    request, lockstep rounds, and a batch line per rank per round written to the log."""
    CHUNK, VERIFY = 100, 6

    def __init__(self, log, ranks=2, gate=0):
        self.log, self.ranks, self.lock, self.stop = open(log, "a"), ranks, threading.Lock(), threading.Event()
        # gate N: TokenSpeed's prefill-delay gate with --prefill-single-round, prompts admitted on one round in N + 1
        # while any rank decodes (an idle engine admits at once)
        self.gate, self.since_prefill = gate, 0
        self.pending = {r: [] for r in range(ranks)}   # [tokens left, done event, usage, decode-after]
        self.decoding = {r: {} for r in range(ranks)}  # id -> context
        self.cache = {r: [] for r in range(ranks)}
        self.loop = threading.Thread(target=self.rounds, daemon=True)
        self.loop.start()

    def rank(self, cid):
        return int(hashlib.sha256(cid.encode()).hexdigest(), 16) % self.ranks

    def admit(self, cid, prompt, stream):
        r, n = self.rank(cid), len(prompt.split())
        with self.lock:
            cached = max((len(p.split()) for p in self.cache[r] if prompt.startswith(p)), default=0)
            cached = min(cached, n - 1)
            job = [n - cached, threading.Event(), {"prompt_tokens": n, "prompt_tokens_details": {"cached_tokens": cached}},
                   stream, cached, prompt, r]
            self.pending[r].append(job)
        return job

    def rounds(self):
        while not self.stop.is_set():
            t, dur = time.time(), 0.004
            with self.lock:
                held = bool(self.gate) and any(self.decoding.values()) and self.since_prefill % (self.gate + 1) != 0
                admitted = False
                for r in range(self.ranks):
                    rows = len(self.decoding[r])
                    budget, new_seq, new_tok, cached = self.CHUNK - self.VERIFY * rows, 0, 0, 0
                    while self.pending[r] and budget > 0 and not held:
                        job = self.pending[r][0]
                        take = min(job[0], budget)
                        cached += job[4]; job[4] = 0
                        job[0] -= take; budget -= take; new_seq += 1; new_tok += take
                        if job[0] == 0:
                            self.pending[r].pop(0)
                            self.cache[r].append(job[5])
                            if job[3] is not None:
                                self.decoding[r][id(job)] = job[2]["prompt_tokens"]
                            job[1].set()
                        else:
                            break
                    ctx = sum(self.decoding[r].values()) / rows if rows else 0.0
                    if new_seq:
                        admitted = True
                        kind = "Mix" if rows else "Prefill"
                        self.log.write(batch(t, kind, r, new_seq=new_seq, new_token=new_tok + self.VERIFY * rows,
                                             cached_token=cached, running_req=rows + new_seq))
                        dur = max(dur, 0.012)
                    elif rows:
                        self.log.write(batch(t, "Decode", r, running_req=rows, seq=round(ctx, 1)))
                        dur = max(dur, 0.006)
                self.since_prefill = 1 if admitted else self.since_prefill + 1
                self.log.flush()
            time.sleep(dur)

    def end_decode(self, job):
        with self.lock:
            self.decoding[job[6]].pop(id(job), None)


def fake_server(engine):
    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path in ("/start_profile", "/stop_profile"):
                # the control calls of drive --profile-activities: a stop writes one record a rank
                engine.controls = getattr(engine, "controls", []) + [(self.path, body, time.time())]
                if self.path == "/start_profile":
                    engine.profile_dir = body["output_dir"]
                else:
                    for r in range(engine.ranks):
                        Path(engine.profile_dir, f"p-DP{r}.expert-load.pt").write_bytes(b"x")
                out = b'{"success": true}'
                self.send_response(200); self.send_header("Content-Length", str(len(out))); self.end_headers()
                self.wfile.write(out)
                return
            job = engine.admit(self.headers["X-Correlation-ID"], body["prompt"], True if body.get("stream") else None)
            job[1].wait()
            if not body.get("stream"):
                out = json.dumps({"choices": [{"text": "x"}], "usage": job[2]}).encode()
                self.send_response(200); self.send_header("Content-Length", str(len(out))); self.end_headers()
                self.wfile.write(out)
                return
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
            try:
                while not engine.stop.is_set():
                    self.wfile.write(b'data: {"choices":[{"text":"x"}]}\n\n'); self.wfile.flush()
                    time.sleep(0.01)
            except OSError:
                pass
            finally:
                engine.end_decode(job)
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def word_tokenizer(path):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    vocab = {"[UNK]": 0, **{f"w{i}": i + 1 for i in range(200)}}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.decoder = decoders.WordPiece(prefix="##")
    tok.save(str(path))
    return path


def test_round_budget_sets_a_mixed_ranks_prompt_target() -> None:
    """A build serving a 1,024-token chunk on a 2,560-token spec: each mixed rank's prompt target is 1,024 less its
    own verify rows; decode kinds are unchanged; without the budget the spec's round holds."""
    spec = json.loads(SPEC.read_text())
    mix = dict(spec["kinds"][0], decode_requests_per_rank=83, decode_requests_by_rank=[105, 96, 91, 86, 81, 75, 68, 56],
               prefill_tokens_per_step=2062)
    t = step_proxy.kind_target(mix, 8, 6, 1024)
    assert t["prompt_tokens_by_rank"] == [1024 - 6 * d for d in mix["decode_requests_by_rank"]]
    assert t["prompt_tokens"] == 1024 - 6 * 83 and t["round_budget"] == 1024
    assert step_proxy.kind_target(mix, 8, 6)["prompt_tokens_by_rank"][0] == 2062 + 6 * 83 - 6 * 105
    dec = step_proxy.kind_target(spec["kinds"][1], 8, 6, 1024)
    assert dec["prompt_tokens"] == 0 and dec["prompt_tokens_by_rank"] is None
    row = {"step_ms": 100.0, "kind": "Mix", "rank": 0, "decode_rows": 105, "prompt_tokens": 1024 - 630,
           "peer_kinds": {"Mix": 7}}
    assert step_proxy.round_matches(row, t, 8)[0] and not step_proxy.round_matches(
        row, step_proxy.kind_target(mix, 8, 6), 8)[0]


def test_sampled_stream_plan_and_prompts(tmp_path) -> None:
    """A kind with a prefill_request_sample: its stream draws [prompt, cached] per request (rank r's n-th request
    entry r + n x ranks), each a prefix of the rank's stream base (one per rank, as long as the largest cached prefix)
    plus a distinct rest, a cold entry (cached < 64) no base at all; --stream-median and --stream-max-prompt."""
    from types import SimpleNamespace
    spec = json.loads(SPEC.read_text())
    spec["layout"] = {"dp": 2, "ep": 2, "gpus": 2}
    name = spec["kinds"][0]["name"]
    spec["kinds"][0]["prefill_request_sample"] = [[400, 380], [300, 0], [500, 450]]
    p = step_proxy.plan(spec)
    st = p["streams"][name]
    assert st["sample"] == [[400, 380], [300, 0], [500, 450]] and st["prefix_tokens"] == 0
    assert p["stream_base_tokens"] == 450 and abs(st["sample_prefix_hit_share"] - 830 / 1200) < 1e-12
    assert abs(st["sample_computed_position_mean"] - (20 * 390 + 300 * 150 + 50 * 475) / 370) < 1e-9
    med = step_proxy.plan(spec, stream_sample=False)
    assert "sample" not in med["streams"][name] and med["stream_base_tokens"] == 0
    assert p["fill_prompt_tokens_per_rank"] - med["fill_prompt_tokens_per_rank"] == 450 - med["streams"][name][
        "prefix_tokens"]
    assert step_proxy.plan(spec, stream_max_prompt=450)["streams"][name]["sample"] == [[400, 380], [300, 0]]
    a = SimpleNamespace(context_tol=0.1, min_rounds=200, min_hold_seconds=20.0, max_hold_seconds=90.0,
                        establish_rounds=5, stream_median=False, stream_max_prompt=None, peer_tol_ms=20.0,
                        base_url="http://127.0.0.1:1", model="m", nonce="n", out=str(tmp_path / "out"))
    d = step_proxy.Driver(a, spec)
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(" ".join(f"w{i % 200}" for i in range(5000)))
    d.bank = step_proxy.Bank(str(word_tokenizer(tmp_path / "tokenizer.json")), [str(corpus)], 10 ** 6)
    base = d.base_text(0, 450)
    t00 = d.stream_text(name, 0, 0)            # entry 0: 380 cached of 400
    assert t00.startswith(d.base_text(0, 380) + "\n") and base.startswith(d.base_text(0, 380))
    assert d.stream_text(name, 1, 0) == d.bank.prompt("n " + name + " rank1 turn0", 300)  # entry 1: cold, no base
    assert d.stream_text(name, 0, 1).startswith(d.base_text(0, 450) + "\n")         # entry (0 + 1 x 2) % 3 = 2
    assert not d.stream_text(name, 1, 0).startswith(d.base_text(1, 64)[:20])


def test_measure_window_times_a_kind_in_an_explicit_window() -> None:
    ph = step_proxy.window_phases(json.loads(SPEC.read_text()) | {"layout": {"dp": 2, "ep": 2, "gpus": 2}},
                                  [json.loads(SPEC.read_text())["kinds"][0]["name"]
                                   + "=2026-12-05T10:00:00Z,2026-12-05T10:01:00Z"], 1024)
    assert ph["ranks"] == [0, 1] and ph["round_budget"] == 1024 and ph["phases"][0]["type"] == "kind"
    import pytest
    with pytest.raises(SystemExit):
        step_proxy.window_phases(json.loads(SPEC.read_text()), ["nope=2026-12-05T10:00:00Z,2026-12-05T10:01:00Z"])
    with pytest.raises(SystemExit):
        step_proxy.window_phases(json.loads(SPEC.read_text()), [json.loads(SPEC.read_text())["kinds"][0]["name"]
                                                                 + "=2026-12-05T10:01:00Z,2026-12-05T10:00:00Z"])


def test_agentx_bank_composes_separated_blocks(tmp_path, monkeypatch) -> None:
    pool = list(range(1, 201))
    toks = step_proxy.compose_blocks(pool, 0, "k", 130, 64)
    # blocks of 64: the separation token, then 63 contiguous pool tokens (wrapping at the pool's end)
    assert len(toks) == 130 and [i for i, t in enumerate(toks) if t == 0] == [0, 64, 128]
    for start, end in ((1, 64), (65, 128), (129, 130)):
        run = toks[start:end]
        assert all((b - a) % 200 == 1 for a, b in zip(run, run[1:])), run
    assert toks == step_proxy.compose_blocks(pool, 0, "k", 130, 64)
    assert toks != step_proxy.compose_blocks(pool, 0, "k2", 130, 64)
    assert step_proxy.compose_blocks(pool, None, "k", 70, 64)[:64] == toks[1:64] + [toks[63] % 200 + 1]
    calls = []

    def pool_fn(tokenizer_dir, seed):
        calls.append((tokenizer_dir, seed))
        return pool, 0, "test"
    tok = word_tokenizer(tmp_path / "tokenizer.json")
    bank = step_proxy.Bank(str(tok), None, 0, "agentx", 7, 64, pool_fn=pool_fn)
    assert calls == [(str(tmp_path), 7)]
    assert bank.describe() == {"bank": "agentx", "files": 0, "bank_tokens": 200, "bank_seed": 7, "block_tokens": 64,
                               "block_separation_token": 0, "agentx_harness": "test"}
    text = bank.prompt("k", 138)
    assert text.startswith("[k]\n") and text == bank.prompt("k", 138)
    # the separation token stays in the text (decoded with skip_special_tokens=False)
    assert text.split("\n", 1)[1].split()[0] == "[UNK]"
    # drive's source bank needs a corpus, and --kinds names of the spec
    import pytest
    with pytest.raises(SystemExit):
        step_proxy.main(["drive", "--spec", str(SPEC), "--out", str(tmp_path / "o"), "--base-url", "http://x:1",
                         "--log", str(tmp_path / "log"), "--tokenizer", str(tok)])
    with pytest.raises(SystemExit):
        step_proxy.main(["drive", "--spec", str(SPEC), "--out", str(tmp_path / "o"), "--base-url", "http://x:1",
                         "--log", str(tmp_path / "log"), "--tokenizer", str(tok), "--corpus", str(tmp_path),
                         "--kinds", "no-such-kind"])


def test_drive_end_to_end_against_a_fake_server(tmp_path) -> None:
    spec = json.loads(SPEC.read_text())
    spec["layout"] = {"dp": 2, "ep": 2, "gpus": 2}
    # per rank, busiest first: mix holds 6 and 3 (its rank 1 prompt target 100 - 6 x 3 = 82 tokens), dec-big 4 and
    # 4, so rank 1 gains a request between the two kinds
    spec["kinds"] = [
        dict(spec["kinds"][0], name="mix", decode_requests_per_rank=4.5, decode_requests_by_rank=[6, 3],
             decode_context_tokens=300, prefill_tokens_per_step=73, prefill_prompt_tokens=400,
             prefill_prefix_hit_share=0.75),
        dict(spec["kinds"][1], name="dec-big", decode_requests_per_rank=4, decode_requests_by_rank=[4, 4],
             decode_context_tokens=300),
        dict(spec["kinds"][2], name="dec-small", decode_requests_per_rank=1, decode_context_tokens=120)]
    sp = tmp_path / "spec.json"
    sp.write_text(json.dumps(spec))
    log = tmp_path / "server.stderr.log"
    log.write_text("")
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(" ".join(f"w{i % 200}" for i in range(5000)))
    engine = FakeEngine(log)
    srv = fake_server(engine)
    try:
        out = tmp_path / "out"
        rc = step_proxy.main(["drive", "--spec", str(sp), "--out", str(out), "--base-url",
                              f"http://127.0.0.1:{srv.server_address[1]}", "--log", str(log),
                              "--tokenizer", str(word_tokenizer(tmp_path / "tokenizer.json")),
                              "--corpus", str(corpus), "--min-rounds", "30", "--min-hold-seconds", "1",
                              "--max-hold-seconds", "8", "--establish-timeout", "30", "--ramp-timeout", "30",
                              "--context-tol", "0.1"])
    finally:
        engine.stop.set()
        srv.shutdown()
    res = json.loads((out / "proxy.json").read_text())
    phases = json.loads((out / "phases.json").read_text())
    assert rc == 0, phases["errors"]
    assert set(phases["routing"]["ids"]) == {"0", "1"}
    assert [p["name"] for p in phases["phases"]] == [
        "bank", "route", "fill", "ramp:g0", "establish:mix", "kind:mix", "establish:dec-big", "kind:dec-big",
        "ramp:g1", "establish:dec-small", "kind:dec-small"]
    fill = phases["phases"][2]
    # group g0 holds 6 and 4 (its kinds' largest per rank), g1 1 and 1, and one stream prefix a rank
    assert fill["requests"] == (6 + 4) + (1 + 1) + 2 and fill["failed"] == 0 and fill["cached_tokens_total"] == 0
    assert phases["phases"][3]["decode_requests_by_rank"] == [6, 4]
    # the stream's requests in flight end before the next kind is established: no Mix round in a decode window
    assert "line-Mix" not in res["kinds"]["dec-big"]["reasons"], res["kinds"]["dec-big"]["reasons"]
    for name, d in (("mix", [6, 3]), ("dec-big", [4, 4]), ("dec-small", [1, 1])):
        k = res["kinds"][name]
        # a round matches only with the rank's own decode requests (and prompt tokens)
        assert k["min_matched_rounds_per_rank"] >= 30, (name, k)
        assert k["target"]["decode_rows_by_rank"] == d
    assert res["kinds"]["dec-big"]["composition"]["decode_rows"]["median"] == 4
    # per rank: its own decode rows (busiest first) and, on mixed rounds, prompt tokens; the median against the spec's
    assert [res["kinds"]["mix"]["per_rank"][r]["decode_rows_median"] for r in ("0", "1")] == [6, 3]
    assert res["kinds"]["mix"]["per_rank"]["1"]["prompt_tokens_median"] == 82
    sm = spec["kinds"][0]["measured_step_ms"]["median"]
    assert abs(res["kinds"]["mix"]["median_vs_spec"] - (res["kinds"]["mix"]["step_ms"]["median"] / sm - 1)) < 1e-12
    assert "| vs spec |" in step_proxy.render_result(res)
    assert res["kinds"]["mix"]["target"]["prompt_tokens_by_rank"] == [64, 82]
    assert res["kinds"]["mix"]["stream_cached_share"] > 0.7



def test_drive_kinds_drives_only_the_named_kinds(tmp_path) -> None:
    spec = json.loads(SPEC.read_text())
    spec["layout"] = {"dp": 2, "ep": 2, "gpus": 2}
    spec["kinds"] = [dict(spec["kinds"][1], name="dec-big", decode_requests_per_rank=4, decode_requests_by_rank=[4, 4],
                          decode_context_tokens=300),
                     dict(spec["kinds"][2], name="dec-small", decode_requests_per_rank=1, decode_context_tokens=120)]
    sp = tmp_path / "spec.json"
    sp.write_text(json.dumps(spec))
    log = tmp_path / "server.stderr.log"
    log.write_text("")
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(" ".join(f"w{i % 200}" for i in range(5000)))
    engine = FakeEngine(log)
    srv = fake_server(engine)
    try:
        out = tmp_path / "out"
        rc = step_proxy.main(["drive", "--spec", str(sp), "--out", str(out), "--base-url",
                              f"http://127.0.0.1:{srv.server_address[1]}", "--log", str(log),
                              "--tokenizer", str(word_tokenizer(tmp_path / "tokenizer.json")),
                              "--corpus", str(corpus), "--min-rounds", "20", "--min-hold-seconds", "1",
                              "--max-hold-seconds", "5", "--establish-timeout", "30", "--ramp-timeout", "30",
                              "--kinds", "dec-small", "--no-fill"])
    finally:
        engine.stop.set()
        srv.shutdown()
    phases = json.loads((out / "phases.json").read_text())
    assert rc == 0, phases["errors"]
    assert [p["name"] for p in phases["phases"]] == ["bank", "route", "fill", "ramp:g0", "establish:dec-small",
                                                    "kind:dec-small"]
    assert phases["phases"][2]["skipped"] and phases["phases"][2]["requests"] == 0  # --no-fill: the ramp prefills
    assert list(json.loads((out / "proxy.json").read_text())["kinds"]) == ["dec-small"]


def test_drive_profile_activities_frame_the_ramps_and_kinds(tmp_path) -> None:
    """--profile-activities EXPERT_LOAD --profile-dir DIR: /start_profile after the fill, /stop_profile after the last
    kind, both recorded as setup phases (measure ignores them), the files the stop wrote listed."""
    spec = json.loads(SPEC.read_text())
    spec["layout"] = {"dp": 2, "ep": 2, "gpus": 2}
    spec["kinds"] = [dict(spec["kinds"][2], name="dec-small", decode_requests_per_rank=1, decode_context_tokens=120)]
    sp = tmp_path / "spec.json"
    sp.write_text(json.dumps(spec))
    log = tmp_path / "server.stderr.log"
    log.write_text("")
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(" ".join(f"w{i % 200}" for i in range(5000)))
    engine = FakeEngine(log)
    srv = fake_server(engine)
    common = ["drive", "--spec", str(sp), "--base-url", f"http://127.0.0.1:{srv.server_address[1]}", "--log", str(log),
              "--tokenizer", str(word_tokenizer(tmp_path / "tokenizer.json")), "--corpus", str(corpus)]
    try:
        try:  # the two options go together
            step_proxy.main(common + ["--out", str(tmp_path / "bad"), "--profile-activities", "EXPERT_LOAD"])
            raise AssertionError("--profile-activities without --profile-dir was accepted")
        except SystemExit as exc:
            assert exc.code == 2
        out, prof = tmp_path / "out", tmp_path / "expert-load"
        rc = step_proxy.main(common + ["--out", str(out), "--min-rounds", "20", "--min-hold-seconds", "1",
                                       "--max-hold-seconds", "5", "--establish-timeout", "30", "--ramp-timeout", "30",
                                       "--profile-activities", "EXPERT_LOAD", "--profile-dir", str(prof)])
    finally:
        engine.stop.set()
        srv.shutdown()
    phases = json.loads((out / "phases.json").read_text())
    assert rc == 0, phases["errors"]
    assert [p["name"] for p in phases["phases"]] == ["bank", "route", "fill", "profile:start", "ramp:g0",
                                                    "establish:dec-small", "kind:dec-small", "profile:stop"]
    assert [(c[0], c[1]) for c in engine.controls] == [
        ("/start_profile", {"activities": ["EXPERT_LOAD"], "output_dir": str(prof)}), ("/stop_profile", {})]
    assert phases["phases"][3]["status"] == 200 and phases["phases"][3]["activities"] == ["EXPERT_LOAD"]
    assert phases["phases"][-1]["files"] == ["p-DP0.expert-load.pt", "p-DP1.expert-load.pt"]
    assert list(json.loads((out / "proxy.json").read_text())["kinds"]) == ["dec-small"]


def test_a_failed_ramp_cancels_the_held_requests(tmp_path) -> None:
    """A ramp that cannot reach its composition (here a timeout of 0 s) ends the drive, and every decode request it
    held is cancelled (its stream closed), so none stays open in the server for the next client."""
    spec = json.loads(SPEC.read_text())
    spec["layout"] = {"dp": 2, "ep": 2, "gpus": 2}
    spec["kinds"] = [dict(spec["kinds"][2], name="dec-small", decode_requests_per_rank=2, decode_context_tokens=120)]
    sp = tmp_path / "spec.json"
    sp.write_text(json.dumps(spec))
    log = tmp_path / "server.stderr.log"
    log.write_text("")
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(" ".join(f"w{i % 200}" for i in range(5000)))
    engine = FakeEngine(log)
    srv = fake_server(engine)
    import pytest
    try:
        a = ["drive", "--spec", str(sp), "--out", str(tmp_path / "out"), "--base-url",
             f"http://127.0.0.1:{srv.server_address[1]}", "--log", str(log),
             "--tokenizer", str(word_tokenizer(tmp_path / "tokenizer.json")), "--corpus", str(corpus),
             "--no-fill", "--ramp-timeout", "0"]
        with pytest.raises(SystemExit):
            step_proxy.main(a)
        deadline = time.time() + 5
        while time.time() < deadline and any(engine.decoding[r] for r in range(2)):
            time.sleep(0.05)
        assert not any(engine.decoding[r] for r in range(2)), engine.decoding
    finally:
        engine.stop.set()
        srv.shutdown()

def test_a_failed_ramp_still_stops_the_profile(tmp_path) -> None:
    """--profile-activities on a drive whose ramp fails: /stop_profile is still posted, its phase saved."""
    spec = json.loads(SPEC.read_text())
    spec["layout"] = {"dp": 2, "ep": 2, "gpus": 2}
    spec["kinds"] = [dict(spec["kinds"][2], name="dec-small", decode_requests_per_rank=2, decode_context_tokens=120)]
    sp = tmp_path / "spec.json"
    sp.write_text(json.dumps(spec))
    log = tmp_path / "server.stderr.log"
    log.write_text("")
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(" ".join(f"w{i % 200}" for i in range(5000)))
    engine = FakeEngine(log)
    srv = fake_server(engine)
    import pytest
    out, prof = tmp_path / "out", tmp_path / "expert-load"
    try:
        with pytest.raises(SystemExit):
            step_proxy.main(["drive", "--spec", str(sp), "--out", str(out), "--base-url",
                             f"http://127.0.0.1:{srv.server_address[1]}", "--log", str(log),
                             "--tokenizer", str(word_tokenizer(tmp_path / "tokenizer.json")), "--corpus", str(corpus),
                             "--no-fill", "--ramp-timeout", "0",
                             "--profile-activities", "EXPERT_LOAD", "--profile-dir", str(prof)])
    finally:
        engine.stop.set()
        srv.shutdown()
    assert [c[0] for c in engine.controls] == ["/start_profile", "/stop_profile"]
    phases = json.loads((out / "phases.json").read_text())["phases"]
    assert phases[-1]["name"] == "profile:stop" and phases[-1]["status"] == 200


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))


def test_extend_by_rank_target_match_check_and_scale(tmp_path) -> None:
    """A mixed kind whose extend_by_rank leaves rank 2 decoding beside the others' chunks: rank 2's round matches as a
    Decode line with its own decode rows and no prompt target, the others as Mix lines with theirs, and only when
    exactly the marked number of ranks extends; check_spec refuses a bad mark; scale keeps the share of extending
    ranks; a spec without the mark behaves as before (every rank extends)."""
    spec = per_rank_spec()
    k = dict(spec["kinds"][0], extend_by_rank=[1, 1, 0, 1, 1, 1, 1, 1], extend_ranks=7)
    t = step_proxy.kind_target(k, 8, 6)
    assert t["line_by_rank"][2] == "Decode" and t["extend_ranks"] == 7 and t["prompt_tokens_by_rank"][2] == 0
    assert t["prompt_tokens_by_rank"][0] == 2038 + 6 * 87 - 6 * 105
    mix = {"rank": 0, "kind": "Mix", "step_ms": 150.0, "decode_rows": 105, "prompt_tokens": 1930,
           "peer_kinds": {"Mix": 6, "Decode": 1, "Prefill": 0}}
    dec = {"rank": 2, "kind": "Decode", "step_ms": 150.0, "decode_rows": 91, "prompt_tokens": 0,
           "peer_kinds": {"Mix": 7, "Decode": 0, "Prefill": 0}}
    assert step_proxy.round_matches(mix, t, 8) == (True, "matched")
    assert step_proxy.round_matches(dec, t, 8) == (True, "matched")
    assert step_proxy.round_matches(dict(dec, decode_rows=60), t, 8) == (False, "decode-rows")
    assert step_proxy.round_matches(dict(mix, peer_kinds={"Mix": 7, "Decode": 0}), t, 8) == (False, "peers-not-lockstep")
    assert step_proxy.round_matches(dict(dec, kind="Mix", prompt_tokens=2000), t, 8) == (False, "line-Mix")
    assert step_proxy.round_matches(dict(mix, rank=2), t, 8) == (False, "line-Mix")
    # without the mark: every rank's line is Mix, as before
    assert "line_by_rank" not in step_proxy.kind_target(spec["kinds"][0], 8, 6)
    assert step_proxy.kind_extend_by_rank(spec["kinds"][0], 8) == [True] * 8
    assert step_proxy.kind_extend_by_rank(spec["kinds"][1], 8) == [False] * 8
    spec["kinds"][0] = k
    step_proxy.check_spec(spec)
    assert step_proxy.plan(spec, fill_tokens_per_s=25000.0)["order"][0]["extend_by_rank"] == [1, 1, 0, 1, 1, 1, 1, 1]
    for bad in ([1] * 7, [0] * 8, [1, 1, 2, 1, 1, 1, 1, 1]):
        try:
            step_proxy.check_spec(dict(spec, kinds=[dict(k, extend_by_rank=bad, extend_ranks=sum(bad))] + spec["kinds"][1:]))
        except SystemExit as e:
            assert "extend_by_rank" in str(e)
        else:
            raise AssertionError(bad)
    try:
        step_proxy.check_spec(dict(spec, kinds=[dict(k, extend_ranks=8)] + spec["kinds"][1:]))
    except SystemExit as e:
        assert "extend_ranks 8" in str(e)
    else:
        raise AssertionError("extend_ranks")
    sc = step_proxy.scale_spec(spec, 4, 4, 4)
    assert sum(sc["kinds"][0]["extend_by_rank"]) == round(7 * 4 / 8)
    assert sc["kinds"][0]["extend_ranks"] == sum(sc["kinds"][0]["extend_by_rank"])
    step_proxy.check_spec(sc)


def test_drive_holds_a_kind_in_which_one_rank_only_decodes(tmp_path) -> None:
    """A gate-off kind on two ranks: rank 0 (the busiest, 6 requests) only decodes while rank 1 (3 requests) takes a
    prompt chunk every round; the stream feeds rank 1 only, and the kind's rounds match on both ranks."""
    spec = json.loads(SPEC.read_text())
    spec["layout"] = {"dp": 2, "ep": 2, "gpus": 2}
    spec["kinds"] = [
        dict(spec["kinds"][0], name="mix-part", decode_requests_per_rank=4.5, decode_requests_by_rank=[6, 3],
             decode_context_tokens=300, prefill_tokens_per_step=73, prefill_prompt_tokens=400,
             prefill_prefix_hit_share=0.75, extend_by_rank=[0, 1], extend_ranks=1, share_of_rank_time=0.4),
        dict(spec["kinds"][0], name="mix-all", decode_requests_per_rank=4.5, decode_requests_by_rank=[6, 3],
             decode_context_tokens=300, prefill_tokens_per_step=73, prefill_prompt_tokens=400,
             prefill_prefix_hit_share=0.75, extend_by_rank=[1, 1], extend_ranks=2, share_of_rank_time=0.5)]
    sp = tmp_path / "spec.json"
    sp.write_text(json.dumps(spec))
    log = tmp_path / "server.stderr.log"
    log.write_text("")
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(" ".join(f"w{i % 200}" for i in range(5000)))
    engine = FakeEngine(log)
    srv = fake_server(engine)
    try:
        out = tmp_path / "out"
        rc = step_proxy.main(["drive", "--spec", str(sp), "--out", str(out), "--base-url",
                              f"http://127.0.0.1:{srv.server_address[1]}", "--log", str(log),
                              "--tokenizer", str(word_tokenizer(tmp_path / "tokenizer.json")),
                              "--corpus", str(corpus), "--min-rounds", "30", "--min-hold-seconds", "1",
                              "--max-hold-seconds", "8", "--establish-timeout", "30", "--ramp-timeout", "30"])
    finally:
        engine.stop.set()
        srv.shutdown()
    res = json.loads((out / "proxy.json").read_text())
    phases = json.loads((out / "phases.json").read_text())
    assert rc == 0, phases["errors"]
    part, full = res["kinds"]["mix-part"], res["kinds"]["mix-all"]
    assert part["target"]["line_by_rank"] == ["Decode", "Mix"] and part["min_matched_rounds_per_rank"] >= 30, part
    assert full["min_matched_rounds_per_rank"] >= 30, full
    assert part["per_rank"]["0"]["prompt_tokens_median"] is None and part["per_rank"]["1"]["prompt_tokens_median"] == 82
    assert [p.get("extend_by_rank") for p in phases["phases"] if p["type"] == "kind"] in ([[0, 1], [1, 1]],
                                                                                         [[1, 1], [0, 1]])


def gated_lines(gate=3, cycles=12, prompt=2038):
    """Two ranks under the prefill-delay gate: every cycle, one Mix round (87 decode rows beside a `prompt`-token
    chunk) and then `gate` decode-only rounds on both ranks, as TokenSpeed's gate 16 runs at DEP8 C=1024 (one round
    in 17 extends, r2-proxy-fix)."""
    lines, t = [], T
    for _ in range(cycles):
        for r in range(2):
            lines.append(batch(t + 0.001 * r, "Mix", r, new_seq=1, new_token=prompt + 6 * 87, running_req=88))
        t += 0.090
        for g in range(gate):
            for r in range(2):
                lines.append(batch(t + 0.001 * r, "Decode", r, running_req=88, seq=128000.0))
            # lines are written at dispatch, one round ahead (batch_log.ROUND_LAG): the gap after the first Decode
            # line is the Mix round's
            t += 0.150 if g == 0 else 0.090
    return lines, t


def test_prefill_gate_counts_a_gated_kinds_prompt_carrying_rounds_only() -> None:
    """A mixed kind under the gate: without prefill_gate its decode-only rounds fail it (line-Decode) and the establish
    rule never holds (main 2e9b2d76's three mixed kinds, 301 s each); with it they are gate_held, left out, and the
    kind's rounds are its Mix rounds, established at the fifth; a Mix round off the prompt target still fails."""
    spec = step_proxy.load_spec(SPEC)
    lines, end = gated_lines()
    events = batch_log.parse_lines(lines)
    rows = batch_log.round_rows(events, T, end, verify_rows=6)
    target = step_proxy.kind_target(spec["kinds"][0], 2, 6)
    mix_rows = [r for r in rows if r["kind"] == "Mix" and r["step_ms"] is not None]
    assert all(step_proxy.round_matches(r, target, 2)[0] for r in mix_rows)
    assert all(step_proxy.gate_held(r, target) for r in rows if r["kind"] == "Decode")
    assert not any(step_proxy.gate_held(r, step_proxy.kind_target(spec["kinds"][1], 2, 6)) for r in rows)
    by, held = step_proxy.kind_rounds(rows, target, 2)
    assert held == 0 and not step_proxy.is_established(by, [0, 1], 5)
    by, held = step_proxy.kind_rounds(rows, target, 2, prefill_gate=True)
    assert held == sum(1 for r in rows if r["kind"] == "Decode" and r["step_ms"] is not None)
    assert step_proxy.is_established(by, [0, 1], 5) and all(len(v) == 12 for v in by.values())
    assert step_proxy.established_at(rows, target, [0, 1], 5) is None
    assert step_proxy.established_at(rows, target, [0, 1], 5, prefill_gate=True) == \
        next(r["utc"] for r in rows if r["kind"] == "Mix" and r["rank"] == 1 and r["round"] == 4 * 4)
    window = f"mix-d87-c128k={ts(T)},{ts(end)}"
    off = step_proxy.measure(spec, None, step_proxy.window_phases(
        dict(spec, layout={"dp": 2, "ep": 2, "gpus": 2}), [window], establish_rounds=5), events=events)
    k = off["kinds"]["mix-d87-c128k"]
    assert k["matched_rounds"] == 24 and k["reasons"]["line-Decode"] == k["rounds"] - 24 and k["gate_held_rounds"] == 0
    assert k["established_utc"] is None and k["prefill_gate"] is False
    on = step_proxy.measure(spec, None, step_proxy.window_phases(
        dict(spec, layout={"dp": 2, "ep": 2, "gpus": 2}), [window], prefill_gate=True, establish_rounds=5),
        events=events)["kinds"]["mix-d87-c128k"]
    assert on["rounds"] == on["matched_rounds"] == 24 and on["reasons"] == {"matched": 24}
    assert on["gate_held_rounds"] == k["rounds"] - 24 and on["established_utc"] is not None
    assert math.isclose(on["step_ms"]["median"], 150.0, abs_tol=0.01)
    # a Mix round of half the target (4 requests queued where the spec's round held 7) fails on its prompt tokens
    small = batch_log.round_rows(batch_log.parse_lines(gated_lines(prompt=1019)[0]), T, end, verify_rows=6)
    by, _ = step_proxy.kind_rounds(small, target, 2, prefill_gate=True)
    assert {why for v in by.values() for _, _, why in v} == {"prompt-tokens"}


def test_stream_inflight_auto_queues_the_kinds_prompt_target() -> None:
    """--stream-inflight auto on the DEP8 C=1024 numbers: a kind whose target fills the 32,768-token round (32,127 at
    85 decode rows) keeps ceil(P / u) + 1 requests of u = 3,702 computed tokens in flight, the round full beside a
    chunked remainder; one whose target is below the round's room (9,957) keeps round(P / u); a rank that does not
    extend keeps none. The fixed 4 queued 4 x 3,702 = 14,808 against both (plan --stream-inflight)."""
    spec = json.loads(SPEC.read_text())
    spec["chunk_tokens"] = 32768
    full = dict(spec["kinds"][0], name="full", decode_requests_per_rank=76, decode_requests_by_rank=[85, 63],
                prefill_tokens_per_step=32181, prefill_prompt_tokens=87105, prefill_prefix_hit_share=0.9575)
    part = dict(full, name="part", decode_requests_per_rank=27, decode_requests_by_rank=[32, 23],
                prefill_tokens_per_step=9987)
    one = dict(full, name="one", extend_by_rank=[0, 1])
    spec["layout"] = {"dp": 2, "ep": 2, "gpus": 2}
    spec["kinds"] = [full, part, one]
    p = step_proxy.plan(spec)
    assert p["streams"]["full"]["suffix_tokens"] == 3702 and step_proxy.stream_computed_tokens(p["streams"]["full"]) == 3702
    by = {k["name"]: step_proxy.stream_inflight_by_rank(k, p["streams"][k["name"]], 2, 6, 32768) for k in spec["kinds"]}
    # full: P 32,127 and 32,259 (32,637 less 6 x 85 and 6 x 63) -> 9 + 1; part: P 9,957 and 10,011 -> round(2.7) = 3
    assert by == {"full": [10, 10], "part": [3, 3], "one": [0, 10]}
    adm = step_proxy.stream_admission(spec, p, "auto")
    assert adm["full"]["queued_prompt_tokens_by_rank"] == [32768 - 6 * 85, 32768 - 6 * 63]
    assert adm["part"]["queued_prompt_tokens_by_rank"] == [3 * 3702, 3 * 3702]
    assert all(all(v["within_tolerance_by_rank"]) for v in adm.values())
    four = step_proxy.stream_admission(spec, p, 4)
    assert four["full"]["queued_prompt_tokens_by_rank"] == [4 * 3702] * 2 and four["one"]["inflight_by_rank"] == [0, 4]
    assert not any(four["full"]["within_tolerance_by_rank"]) and not any(four["part"]["within_tolerance_by_rank"])
    # a sampled stream: the mean computed tokens of its entries (a cached prefix below 64 computes the whole prompt)
    assert step_proxy.stream_computed_tokens({"sample": [[400, 380], [300, 0], [500, 450]]}) == (20 + 300 + 50) / 3
    # a round budget other than the spec's chunk sizes against that budget: 8,192 less 6 x 85 -> ceil(2.07) + 1
    assert step_proxy.stream_inflight_by_rank(full, p["streams"]["full"], 2, 6, 32768, round_budget=8192) == [4, 4]
    out = subprocess.run([sys.executable, str(HERE / "step_proxy.py"), "drive", "--spec", str(SPEC), "--out", "x",
                          "--tokenizer", "x", "--stream-inflight", "0"], capture_output=True, text=True)
    assert out.returncode == 2 and "--stream-inflight" in out.stderr


class BigChunkEngine(FakeEngine):
    CHUNK = 400


# a pairing tolerance below the fake's shortest round (its 4 ms sleep), above its zero spread within a round
FAKE_PEER_TOL_MS = "2"


def drive_gated(tmp_path, name, extra, establish_timeout="30"):
    """drive on a two-rank fake under gate 8 (one round in 9 admits prompts), a 400-token chunk: one mixed kind whose
    prompt target (80 tokens a rank beside 3 decode rows) is a fifth of its round's room, as main's
    mix-d20-39-c64k-128k is a third of its; its stream requests compute about 36 tokens each (a 40-token suffix).
    --peer-tol-ms FAKE_PEER_TOL_MS: the fake writes a round's lines with one timestamp and its rounds 4-12 ms apart,
    under the default 20 ms pairing tolerance, so a rank's lone line followed within 20 ms by both ranks' round (rank
    1 finishing the fill a round after rank 0, an order host load decides) paired every later round one round out of
    phase until a 20 ms gap (batch_log.prefill_round_clusters over the whole log): measure's kind window then matched
    no round (line-Decode, peers-not-lockstep) while drive's live view, paired from the window's start, held it
    (r3-tk-flaky: 2 of 4 loaded runs, assert 0 >= 5)."""
    spec = json.loads(SPEC.read_text())
    spec["layout"] = {"dp": 2, "ep": 2, "gpus": 2}
    spec["chunk_tokens"] = 400
    spec["kinds"] = [dict(spec["kinds"][0], name="mix", decode_requests_per_rank=3, decode_requests_by_rank=[3, 3],
                          decode_context_tokens=300, prefill_tokens_per_step=80, prefill_prompt_tokens=400,
                          prefill_prefix_hit_share=0.9)]
    sp = tmp_path / f"{name}-spec.json"
    sp.write_text(json.dumps(spec))
    log = tmp_path / f"{name}.log"
    log.write_text("")
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(" ".join(f"w{i % 200}" for i in range(5000)))
    engine = BigChunkEngine(log, gate=8)
    srv = fake_server(engine)
    out = tmp_path / name
    try:
        rc = step_proxy.main(["drive", "--spec", str(sp), "--out", str(out), "--base-url",
                              f"http://127.0.0.1:{srv.server_address[1]}", "--log", str(log),
                              "--tokenizer", str(word_tokenizer(tmp_path / "tokenizer.json")),
                              "--corpus", str(corpus), "--min-rounds", "15", "--min-hold-seconds", "1",
                              "--max-hold-seconds", "6", "--establish-timeout", establish_timeout,
                              "--ramp-timeout", "30", "--peer-tol-ms", FAKE_PEER_TOL_MS, *extra])
    finally:
        engine.stop.set()
        srv.shutdown()
    return rc, json.loads((out / "phases.json").read_text()), out


def test_drive_forms_a_gated_mixed_kind_with_prefill_gate_and_auto_inflight(tmp_path) -> None:
    """main 2e9b2d76's failure on a fake: under the gate, drive with the defaults never establishes the mixed kind
    (its last rounds line-Decode); --prefill-gate alone leaves the 4 requests in flight queueing 4 x ~36 tokens
    against the 80-token target (prompt-tokens); --prefill-gate --stream-inflight auto keeps 2 a rank and forms and
    holds it, the gate's decode-only rounds counted as gate_held_rounds."""
    rc, ph, _ = drive_gated(tmp_path, "plain", [], "4")
    est = next(p for p in ph["phases"] if p["name"] == "establish:mix")
    assert rc == 1 and not est["established"] and ph["prefill_gate"] is False
    assert {x[4] for v in est["last_rounds"].values() for x in v} & {"line-Decode"}
    rc, ph, _ = drive_gated(tmp_path, "gate", ["--prefill-gate"], "4")
    est = next(p for p in ph["phases"] if p["name"] == "establish:mix")
    assert rc == 1 and not est["established"] and est["stream_inflight_by_rank"] == [4, 4]
    reasons = {x[4] for v in est["last_rounds"].values() for x in v}
    assert "gate-held" in reasons and "line-Decode" not in reasons, reasons
    # the prompt tokens over the whole establish window, as measure --window reads it: a rank's last 10 rounds in the
    # record, taken one round after a gate opening (1 time in 9), hold that opening's Mix round untimed (no-next-line,
    # ROUND_LAG) and miss the one before it, 11 rounds back (r3-tk-flaky: 2 of 20 loaded runs)
    spec = step_proxy.load_spec(tmp_path / "gate-spec.json")
    win = step_proxy.measure(spec, tmp_path / "gate.log", step_proxy.window_phases(
        spec, [f"mix={est['start_utc']},{est['end_utc']}"], prefill_gate=True),
        tol={"peer_tol_ms": float(FAKE_PEER_TOL_MS)})["kinds"]["mix"]
    # (an opening the client has not refilled in time may queue fewer, and match; the stream's first opening may find
    # one rank's request only, a line-Decode round of the other)
    assert win["reasons"].get("prompt-tokens", 0) >= 5 and win["gate_held_rounds"] > win["rounds"], win
    assert 10 * win["reasons"].get("line-Decode", 0) < win["rounds"], win
    rc, ph, out = drive_gated(tmp_path, "auto", ["--prefill-gate", "--stream-inflight", "auto"])
    assert rc == 0, ph["errors"]
    assert ph["prefill_gate"] is True and ph["stream_inflight"] == "auto"
    kind = next(p for p in ph["phases"] if p["name"] == "kind:mix")
    assert kind["stream"]["inflight_by_rank"] == [2, 2] and kind["stream"]["inflight_per_rank"] == "auto"
    res = json.loads((out / "proxy.json").read_text())["kinds"]["mix"]
    assert res["prefill_gate"] is True and res["gate_held_rounds"] > res["rounds"], res
    assert res["min_matched_rounds_per_rank"] >= 5 and res["matched_fraction"] > 0.8, res


def test_the_route_phase_probes_well_past_the_counts_starts_needed() -> None:
    """r2c-screens-s2: pr5-b's route phase stopped at the old 64 probes with 7 ranks of 8 and lost its start; the
    reference starts needed 14 to 43."""
    assert step_proxy.ROUTE_MAX_PROBES >= 4 * 64
