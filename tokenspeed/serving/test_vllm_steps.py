#!/usr/bin/env python3
"""batch_log.py vllm-steps on fixtures/vllm-steps/server.stdout.log: vLLM per-step record lines in the exact format
serving/recipes/vllm-step-record/sitecustomize.py prints them (its STEP_LINE, ANCHOR_LINE and DELAYER_LINE format
strings; build_fixture() writes them, and the test checks the committed file is what it builds), interleaved with
other server-log lines. Two DP engines, 40 steps each: decode-only steps of 34 ms, a 540 ms prompt step every 10th
step (i = 5, 15, 25, 35), 0.5 ms between steps, engine 1 started 0.2 ms after engine 0 and running a dummy batch at
i = 20; each prompt step released by a delayer FIRE 40 ms before it (max_wait, fill, max_wait, fill), with
hold_protected after it. No vLLM is run."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import batch_log  # noqa: E402

FIXTURE = HERE / "fixtures" / "vllm-steps" / "server.stdout.log"
HOOK = HERE.parents[1] / "serving" / "recipes" / "vllm-step-record" / "sitecustomize.py"
T0 = 1_800_000_000.0
PROMPT_AT = (5, 15, 25, 35)
REASONS = ("max_wait", "fill", "max_wait", "fill")


def hook():
    spec = importlib.util.spec_from_file_location("vllm_step_record_hook", HOOK)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # VLLM_STEP_RECORD unset: formats only, nothing patched
    return mod


def build_fixture() -> str:
    h = hook()
    lines = ["(Worker_DP0_EP0 pid=11) INFO 01-15 03:00:00 [gpu_worker.py:300] Free memory on device",
             h.ANCHOR_LINE.format(dp=0, wall=T0 - 1.0, sync_us=40, pid=11),
             h.ANCHOR_LINE.format(dp=1, wall=T0 - 1.0, sync_us=42, pid=12)]
    records = []
    for dp in (0, 1):
        t = T0 + 0.0002 * dp
        for i in range(40):
            if i in PROMPT_AT:
                k = PROMPT_AT.index(i)
                records.append((t - 0.040, h.DELAYER_LINE.format(
                    dp=dp, t=t - 0.040, step=100 + i, reason=REASONS[k], fire=1, prev="hold_fill", run=3,
                    prefillable=8, pending=150000, decodes=8, queue_hot=int(REASONS[k] == "max_wait"), partial=0)))
                records.append((t + 0.010, h.DELAYER_LINE.format(
                    dp=dp, t=t + 0.010, step=101 + i, reason="hold_protected", fire=0, prev=REASONS[k], run=1,
                    prefillable=8, pending=60000, decodes=8, queue_hot=0, partial=0)))
                ms, ctx_reqs, ctx_tokens, gen_reqs, dummy = 540.0, 4 - dp, 20000 - 2000 * dp, 150, 0
            elif dp == 1 and i == 20:
                ms, ctx_reqs, ctx_tokens, gen_reqs, dummy = 30.0, 0, 0, 0, 1
            else:
                ms, ctx_reqs, ctx_tokens, gen_reqs, dummy = 34.0, 0, 0, 152 - dp, 0
            end = t + ms / 1000.0
            records.append((end + 0.003, h.STEP_LINE.format(
                dp=dp, i=i, start=t, end=end, gpu_ms=ms, ctx_reqs=ctx_reqs, ctx_tokens=ctx_tokens, gen_reqs=gen_reqs,
                gen_tokens=gen_reqs * 6, dummy=dummy, read=end + 0.003)))
            t = end + 0.0005
    records.append((T0 + 5, "\x1b[0;36m(RustFrontend pid=9)\x1b[0m \x1b[32mINFO\x1b[0m [log_stats.rs:314] Avg prompt tput"))
    lines += [x for _, x in sorted(records, key=lambda r: r[0])]
    return "\n".join(lines) + "\n"


def _pool_audit_fixture(tmp_path):
    log, export = tmp_path / "server.log", tmp_path / "profile.jsonl"
    # Rank 0 starts late. Nearest starts reuse rank 1's second step without changing total rows or fit counts.
    fmt = hook().STEP_LINE
    lines = []
    for i, offset in enumerate((0, .11, .2, .3, .4, .5)):
        for dp in (0, 1):
            late = i == dp == 0
            start = T0 + offset + (.08 if late else 0)
            ms = 20 if late else 100 if i == 0 else 40
            end = start + ms / 1000
            rows = 1 if dp else i + 1
            prompt = int(i % 2 == 0)
            lines.append(fmt.format(dp=dp, i=i, start=start, end=end, gpu_ms=ms, ctx_reqs=prompt,
                                    ctx_tokens=prompt * (i + 1), gen_reqs=rows, gen_tokens=6 * rows, dummy=0, read=end))
    log.write_text("\n".join(lines))
    export.write_text(json.dumps({
        "metadata": {"request_start_ns": int(T0 * 1e9), "request_end_ns": int((T0 + 1) * 1e9)},
        "metrics": {"time_to_first_token": {"value": 1}, "output_sequence_length": {"value": 2},
                    "inter_token_latency": {"value": 999}, "inter_chunk_latency": {"value": [999]}}}))
    return log, export, lines


def test_pool_audit_respects_timer_index(tmp_path, capsys) -> None:
    import pytest
    log, export, lines = _pool_audit_fixture(tmp_path)
    steps = tmp_path / "steps.json"
    raw, _, _ = batch_log.parse_vllm_steps(lines)
    args = [str(log), "--steps", str(steps), "--aiperf", str(export), "--window", f"{T0},{T0 + 1}",
            "--forced", "1", "--counter", "1"]
    for ranks, expected in ((None, 30), (2, 60)):
        dp = batch_log.vllm_dp_steps(raw, T0, T0 + 1, acceptance=1, index_ranks=ranks)
        steps.write_text(json.dumps(dict(start=T0, end=T0 + 1, dp_steps=dp)))
        batch_log.pool_audit_main(args)
        original = json.loads(capsys.readouterr().out)
        assert original["client"]["rows"] == 27
        assert original["forced_replay"]["p90_ms"] == original["chunk_replay"]["p90_ms"] == expected
        assert original.get("index_audit") == dp.get("index_audit")
    summary_args = [str(log), "--window-from-aiperf", str(export), "--acceptance", "1", "--index-ranks", "2", "--json"]
    with pytest.raises(SystemExit):
        batch_log.vllm_steps_main(summary_args)
    assert "--index-ranks needs --dp-steps" in capsys.readouterr().err
    batch_log.vllm_steps_main(summary_args + ["--dp-steps"])
    steps.write_text(capsys.readouterr().out)
    batch_log.pool_audit_main(args + ["--validate-replay"])
    checked = json.loads(capsys.readouterr().out)
    for key in ("forced_replay", "chunk_replay"):
        assert checked[key].pop("validation")["absolute_sum"] == 999 - 60
    assert checked == original
    # A different aligned range has the same rows. Dropping a step breaks alignment itself.
    other = tmp_path / "other.log"
    args[0] = str(other)
    other.write_text("\n".join(line.replace(" i=", " i=1") for line in lines))
    with pytest.raises(SystemExit):
        batch_log.pool_audit_main(args)
    assert "disagree on timer index audit" in capsys.readouterr().err
    other.write_text("\n".join(lines[1:]))
    with pytest.raises(ValueError, match="consecutive and aligned"):
        batch_log.pool_audit_main(args)


def _request_work_point(point):
    import log_fixtures as logs
    root = point / "aiperf"
    root.mkdir()
    start, stop, end = [int(T0 + t) * 10**9 for t in (0, 2, 4)]
    (root / "aiperf.log").write_text(f"PhaseRecordsStats(phase=CreditPhase.PROFILING, start_ns={start}, "
                                     f"sent_end_ns={stop}, requests_end_ns={end})\n")
    series = [dict(endpoint_url="engine", labels=dict(dp_rank=str(d)), stats=dict(total=3)) for d in (0, 1)]
    metrics = {"tokenspeed:target_forward_dispatches": dict(type="counter", series=series)}
    (root / "server_metrics_export.json").write_text(json.dumps(dict(
        summary=dict(phase_time_ranges=dict(profiling=dict(start_ns=start, end_ns=end))),
        metrics=metrics, warmup_metrics=metrics)))
    records, lines = [], []
    cancelled = "b" * 36
    for d, rid in enumerate(("a" * 36, cancelled)):
        md = dict(x_request_id=rid, request_start_ns=start, request_end_ns=end, was_cancelled=rid == cancelled)
        lengths = dict(input_sequence_length=dict(value=20), usage_prompt_cache_read_tokens=dict(value=10),
                       output_sequence_length=dict(value=6))
        records.append(json.dumps(dict(metadata=md, metrics=lengths)))
        lines += [logs.request_accepted(T0 + .1, rid, 20, max_new=6),
                  logs.batch(T0 + .2, "Prefill", d, new_seq=1, new_token=10, cached_token=10, running_req=1),
                  logs.batch(T0 + 1, "Decode", d, running_req=1),
                  logs.batch(T0 + 2.5, "Decode", d, running_req=1),
                  logs.finish_acc(T0 + 3, rid, 2.5), logs.request_finished(T0 + 3, rid, 20, 10, out=6)]
    lines.append(f'auto-aborting request due to dropped stream request_id="chatcmpl-{cancelled}-0"\n')
    (root / "profile_export.jsonl").write_text("\n".join(records))
    (point / "server.stderr.log").write_text("".join(lines))
    (point / "server.stdout.log").write_text(FIXTURE.read_text())
    return [str(point), "--sent-end-ns", str(stop), "--ranks", "2", "--verify-rows", "6"]


def test_request_work_requires_width(tmp_path, capsys):
    import pytest
    args = [str(tmp_path), "--ranks", "2", "--sent-end-ns", "1800000002000000000"]
    with pytest.raises(SystemExit) as exc:
        batch_log.request_work_main(args)
    assert exc.value.code == 2
    assert "required: --verify-rows" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        batch_log.request_work_main(args + ["--membership", "--forced", "3.51", "--verify-rows", "5"])
    assert "width 6" in capsys.readouterr().err


def test_request_work_cli_cancelled_export_and_dropped_stream(tmp_path):
    cmd = [sys.executable, str(HERE / "batch_log.py"), "request-work", *_request_work_point(tmp_path)]
    ts = json.loads(subprocess.check_output(cmd))
    assert ts["clients"]["cancelled"]["n"] == 1
    assert ts["join"]["groups"]["failed/length"]["min_verifies_dispatched_before_stop"] == 1
    assert ts["join"]["groups"]["drain/length"]["verifies"] == 2
    assert ts["dispatch"]["sending"]["prompt"] == 20 and ts["dispatch"]["grace"]["rows"] == 2
    assert ts["all_dispatch"]["lines"] == ts["counters"]["tokenspeed:target_forward_dispatches"] == 6
    ref = json.loads(subprocess.check_output(cmd + ["--engine", "vllm"]))
    assert ref["indices"] == [0, 39] and ref["all_dispatch"]["complete"] == 40
    assert ref["dropped_streams"] == dict(lines=1, distinct=1, exported=1)
    assert "join" not in ref


def test_joint_support_requires_both_dimensions_and_tracks_rank_pairs():
    def row(g, p, ms):
        return batch_log._work_round(0, ms, g, p, 1, 2, 0, 6 * sum(g), ms, live=10)
    a = row((1, 3), (8, 0), 12)
    b = row((3, 1), (8, 0), 10)
    c = row((2, 2), (8, 0), 11)
    d = row((1, 3), (4, 4), 9)
    assert batch_log.joint_support([[a], [b]], 1, "vector")[0] == 0
    assert batch_log.joint_support([[a], [b]], 1, "exact")[0] == 1
    assert batch_log.joint_support([[a], [c, d]], 1, "exact")[0] == 0
    assert batch_log.joint_support([[a], [b], [d]], 1, "exact")[0] == 0
    assert batch_log.joint_support([[a], [a]], 1, "exact", minimum=2)[0] == 0
    e = row((4, 4), (8, 0), 20)
    cells, (left, right) = batch_log.joint_support([[a, e, c], [b, b, e]], 1, "exact")
    assert (cells, left["rows"], right["rows"]) == (2, 12, 16)
    assert (left["ms"], right["ms"]) == (16, 15)
    assert left["reverse"] == (12 + 40) / 3
    _, (left, right) = batch_log.joint_support([[a, e, c], [b, b, e]], 1, "exact", detail=True)
    assert (left["overlap"], left["weight"], right["negative"]) == ((12 + 40) / 3, 12, (0, 0, 16))
    assert left["cell"][:4] == ((4, 3, 8, 8), 1, 4, 12)


def test_joint_budget_graph_and_eager(capsys):
    rows = [batch_log._work_round(0, 10, g, p, 1, 2, 0, 6 * sum(g), 10)
            for g, p in [((1, 3), (0, 0)), ((4, 5), (0, 0)), ((2, 2), (8, 7))]]
    batch_log._work_budget("test", rows, [1, 2, 4], 20, 6)
    assert [r["bucket"] for r in rows[:2]] == [4, 0]
    assert capsys.readouterr().out == "capacity test 1 4 3 4 2 39 1 0 4 15\n"


def test_joint_dispatch_partial_and_untimed_tail():
    events = [dict(kind="Mix", running=3, new_seq=1, new_token=21, ts=0, dp_rank=0)]
    events += [dict(kind="Decode", running=2, ts=t, dp_rank=d) for t in (.01, .11, .15) for d in range(2)]
    a, b, c, d = batch_log._dispatch_work(events, 2, 6, .002)
    assert (a["G"], a["P"], a["active"], a["kind"]) == (2, 9, 1, "M")
    assert (a["ms"], a["alt"], b["G"], c["ms"], d["ms"]) == (100, 10, 4, None, None)
    batch_log._work_demand([a, b, c, d], [
        dict(phase="profiling", error=False, start=0, end=.11, ttft_s=.01, isl=500)])
    assert [(r["live"], r["isl"]) for r in (a, b, c)] == [(1, None), (1, 500), (0, None)]


class VllmStepsTest(unittest.TestCase):
    def setUp(self) -> None:
        with open(FIXTURE) as fh:
            self.steps, self.anchors, self.delayer = batch_log.parse_vllm_steps(fh)

    def test_joint_timer_work(self):
        rows, audit = batch_log._timer_work(self.steps, T0, T0 + 4, 2, 6)
        self.assertEqual((len(rows), audit["nearest_wrong_pairs"]), (40, 0))
        self.assertEqual((rows[20]["active"], rows[5]["kind"]), (1, "M"))
        self.assertAlmostEqual(rows[5]["ms"], 540)
        self.assertAlmostEqual(rows[5]["alt"], 540.2, places=3)

    def test_common_prefix(self):
        def read(steps, cutoff=T0):
            return batch_log._timer_work(steps, T0, T0 + 4, 2, 6, prefix_after=cutoff)

        for dp in (0, 1):
            rank = sorted((s for s in self.steps if s["dp"] == dp), key=lambda s: s["i"])
            steps = [s for s in self.steps if s is not rank[-1]]
            with self.assertRaises(ValueError):
                read(steps, None)
            rows, audit = read(steps)
            self.assertEqual(len(rows), 39)
            self.assertEqual(audit["excluded"], [s for s in steps if s["i"] == rank[-1]["i"]])
            with self.assertRaises(ValueError):
                read(steps, T0 + 4)
            for missing in (rank[0], rank[5], rank[-2]):
                with self.assertRaises(ValueError):
                    read([s for s in steps if s is not missing])
            with self.assertRaises(ValueError):
                read(steps + [rank[0]])
            with self.assertRaises(ValueError):
                read(rank)

    def test_index_alignment(self) -> None:
        # Rank 0 starts late. Both its starts are closer to rank 1's second step.
        def step(dp, i, start, end, tokens):
            return dict(dp=dp, i=i, start=start, end=end, gpu_ms=(end - start) * 1000, dummy=0,
                        ctx_reqs=int(bool(tokens)), ctx_tokens=tokens, gen_reqs=1, gen_tokens=6)
        steps = [step(0, 1, .08, .10, 2), step(0, 2, .11, .15, 0),
                 step(1, 1, .00, .10, 8), step(1, 2, .11, .15, 0)]
        self.assertEqual(batch_log.vllm_dp_steps(steps, 0, 1)["kinds"]["prompt"]["sum_prompt_tokens"]["mean"], 2)
        dp = batch_log.vllm_dp_steps(steps, 0, 1, index_ranks=2)
        audit = dp["index_audit"]
        self.assertEqual((audit["first"], audit["last"]), (1, 2))
        self.assertEqual((audit["nearest_wrong_pairs"], audit["nearest_changed_rounds"]), (1, 1))
        self.assertEqual(audit["example"], {"reference": steps[0], "nearest": steps[3], "indexed": steps[2]})
        self.assertAlmostEqual(audit["start_spread_ms"]["mean"], 40)
        self.assertAlmostEqual(audit["end_spread_ms"]["mean"], 0)
        self.assertEqual(dp["dp_steps"], 2)
        self.assertIn("matched by timer index", batch_log.render_vllm_dp_steps(dp))
        self.assertEqual(dp["kinds"]["prompt"]["sum_prompt_tokens"]["mean"], 10)
        self.assertEqual(dp["kinds"]["prompt"]["work"], dict(ctx_tokens=10, ctx_reqs=2, gen_reqs=2, gen_tokens=12))
        self.assertAlmostEqual(dp["kinds"]["prompt"]["s"], .06)
        self.assertEqual(dp["kinds"]["decode_only"]["work_by_rank"]["1"]["gen_tokens"], 6)

    def test_index_dummy_rounds(self) -> None:
        dp = batch_log.vllm_dp_steps(self.steps, T0, T0 + 4, index_ranks=2)
        self.assertEqual(dp["dp_steps"], 40)
        self.assertEqual(dp["index_audit"]["nearest_wrong_pairs"], 0)
        decode = dp["kinds"]["decode_only"]
        self.assertEqual(decode["engines_dummy"], {0: 35, 1: 1})
        self.assertEqual(decode["work_by_rank"]["0"]["gen_reqs"], 36 * 152)
        self.assertEqual(decode["work_by_rank"]["1"]["gen_reqs"], 35 * 151)
        self.assertEqual(decode["work"]["gen_tokens"], (36 * 152 + 35 * 151) * 6)
        # The dummy at index 20 also counts when every rank is idle.
        dummy = next(s for s in self.steps if s["dummy"])
        idle = batch_log.vllm_dp_steps([dummy, dict(dummy, dp=0)], T0, T0 + 4, index_ranks=2)["kinds"]["idle"]
        self.assertEqual(idle["engines_dummy"], {2: 1})
        self.assertEqual(idle["no_decode"], 1)
        self.assertAlmostEqual(idle["s"], .03)

    def test_index_rejects_incomplete_or_misaligned_streams(self) -> None:
        steps = [s for s in self.steps if 19 <= s["i"] <= 21]
        cases = {
            "empty": [],
            "missing rank": [s for s in steps if s["dp"] == 0],
            "unexpected rank": [dict(s, dp=2) if s["dp"] else s for s in steps],
            "short stream": steps[:-1],
            "missing dummy": [s for s in steps if not s["dummy"]],
            "gap on both ranks": [s for s in steps if s["i"] != 20],
            "duplicate": [dict(s, i=19) if s["dummy"] else s for s in steps],
            "shifted stream": [dict(s, i=s["i"] + s["dp"]) for s in steps],
        }
        for name, bad in cases.items():
            with self.subTest(name=name), self.assertRaises(ValueError):
                batch_log.vllm_dp_steps(bad, T0, T0 + 4, index_ranks=2)
        # The second rank starts 0.2 ms later. Cutting off just the first rank splits the first round.
        with self.assertRaises(ValueError):
            batch_log.vllm_dp_steps(self.steps, T0 + .0001, T0 + 4, index_ranks=2)

    def test_fixture_is_the_hooks_format(self) -> None:
        self.assertEqual(FIXTURE.read_text(), build_fixture())

    def test_parse(self) -> None:
        self.assertEqual(len(self.steps), 80)
        self.assertEqual(len(self.anchors), 2)
        self.assertEqual(len(self.delayer), 16)
        s = self.steps[0]
        self.assertEqual(set(s), {"dp", "i", "start", "end", "gpu_ms", "ctx_reqs", "ctx_tokens", "gen_reqs",
                                  "gen_tokens", "dummy", "read"})

    def test_whole_span(self) -> None:
        start = T0
        end = max(s["end"] for s in self.steps)
        res = batch_log.vllm_steps(self.steps, self.delayer, start, end)
        r0, r1 = res["ranks"][0], res["ranks"][1]
        self.assertEqual(r0["steps"], 40)
        self.assertEqual(r0["kinds"]["prompt"]["steps"], 4)
        self.assertEqual(r0["kinds"]["decode_only"]["steps"], 36)
        self.assertEqual(r0["kinds"]["dummy"]["steps"], 0)
        self.assertEqual(r1["kinds"]["dummy"]["steps"], 1)
        self.assertEqual(r1["kinds"]["decode_only"]["steps"], 35)
        self.assertAlmostEqual(r0["kinds"]["prompt"]["ms"]["mean"], 540.0)
        self.assertAlmostEqual(r0["kinds"]["decode_only"]["ms"]["p50"], 34.0)
        self.assertAlmostEqual(r0["kinds"]["prompt"]["s"], 2.16)
        self.assertEqual(r0["prompt_tokens_per_prompt_step"]["mean"], 20000)
        self.assertEqual(r1["prompt_tokens_per_prompt_step"]["mean"], 18000)
        self.assertEqual(r0["prompt_requests_per_prompt_step"]["p50"], 4)
        self.assertEqual(r0["decode_rows_per_decode_step"]["p50"], 152)
        self.assertEqual(r0["decode_tokens_per_decode_step"]["p50"], 912)
        self.assertEqual(r0["decode_rows_per_prompt_step"]["p50"], 150)
        self.assertEqual(r0["prompt_tokens"], 80000)
        self.assertEqual(r0["prompt_spacing_steps"]["p50"], 10)
        # 9 decode-only steps and one prompt step, each followed by a 0.5 ms gap
        self.assertAlmostEqual(r0["prompt_spacing_s"]["mean"], 9 * 0.0345 + 0.5405, places=5)
        self.assertAlmostEqual(r0["gap_between_steps_ms"]["p50"], 0.5, places=3)
        self.assertAlmostEqual(r0["not_in_a_step_s"], 39 * 0.0005, places=5)  # engine 0 ends last (engine 1 ran a 30 ms dummy)
        self.assertEqual(r0["missing_indices"], 0)
        self.assertEqual(r0["releases"], {"max_wait": 2, "fill": 2})
        self.assertAlmostEqual(r0["release_lag_ms"]["p50"], 40.0, places=3)
        self.assertAlmostEqual(r0["report_lag_ms"]["p50"], 3.0, places=3)
        self.assertAlmostEqual(r0["decode_only_time_share"], 36 * 0.034 / (end - start), places=6)
        a = res["alignment"]
        self.assertEqual(a["steps"], 40)
        self.assertAlmostEqual(a["start_spread_ms"]["p50"], 0.2, places=3)
        self.assertAlmostEqual(res["pooled_ms"]["prompt"]["mean"], 540.0)
        self.assertEqual(res["pooled_ms"]["prompt"]["n"], 8)

    def test_window_and_release_window(self) -> None:
        # the window holds the steps that start in it: engine 0's first 20 steps start before T0 + 1.3 s
        res = batch_log.vllm_steps(self.steps, self.delayer, T0, T0 + 1.3, release_window=0.03)
        r0 = res["ranks"][0]
        self.assertEqual(r0["kinds"]["prompt"]["steps"], 2)
        self.assertEqual(r0["releases"], {"none in window": 2})  # the FIRE lines are 40 ms before

    def test_cli(self) -> None:
        end = max(s["end"] for s in self.steps)
        cmd = [sys.executable, str(HERE / "batch_log.py"), "vllm-steps", str(FIXTURE), "--window", f"{T0},{end}"]
        done = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("| 0 | 40 (", done.stdout)
        self.assertIn("| fill | max_wait |", done.stdout)
        done = subprocess.run(cmd + ["--json"], capture_output=True, text=True)
        res = json.loads(done.stdout)
        self.assertEqual(res["ranks"]["1"]["kinds"]["dummy"]["steps"], 1)
        self.assertEqual(len(res["anchors"]), 2)
        done = subprocess.run(cmd[:4], capture_output=True, text=True)
        self.assertEqual(done.returncode, 2)
        self.assertIn("give --window or --window-from-aiperf", done.stderr)
        empty = subprocess.run([sys.executable, str(HERE / "batch_log.py"), "vllm-steps", str(HOOK), "--window",
                                f"{T0},{end}"], capture_output=True, text=True)
        self.assertNotEqual(empty.returncode, 0)
        self.assertIn("no vllm-step line (serve with RECIPE_STEP_RECORD=on)", empty.stderr)

    def test_prefill_hold_lines(self) -> None:
        """r1-vllm-hour: vllm-hold lines (the hook's HOLD_LINE) are read beside the steps, not as delayer lines: in the
        window, decisions by reason, releases after a hold with their held_s, and the held time clipped to it"""
        h = hook()
        mk = lambda t, reason, hold, prev, held: h.HOLD_LINE.format(  # noqa: E731
            dp=0, t=T0 + t, step=int((t + 1) * 4), reason=reason, hold=hold, prev=prev, run=1, held_s=held, work=2, x=900,
            x_max=500, queued=3, decodes=40, t_dec_ms=30.0, f_ms=5.0, a_ms_ktok=1.0, b_ms_ktok=2.0)
        lines = [mk(-1.0, "wait", 1, "cold", -1.0), mk(0.5, "cost", 0, "wait", 1.5), mk(1.0, "idle", 1, "cost", -1.0),
                 mk(1.25, "deadline", 0, "idle", 0.25), mk(2.0, "no_decode", 0, "deadline", -1.0),
                 mk(3.0, "wait", 1, "no_decode", -1.0)]
        holds = []
        steps, anchors, delayer = batch_log.parse_vllm_steps(["x INFO other"] + lines, holds)
        self.assertEqual((steps, anchors, delayer), ([], [], []))
        self.assertEqual([d["reason"] for d in holds], ["wait", "cost", "idle", "deadline", "no_decode", "wait"])
        self.assertEqual(batch_log.parse_vllm_steps(lines), ([], [], []))  # without a list: skipped as before
        res = batch_log.vllm_hold_summary(holds, T0, T0 + 4.0)
        self.assertEqual(res["decisions"], 5)
        self.assertEqual(res["releases_after_hold"], 2)
        self.assertEqual(res["release_reasons"], {"cost": 1, "deadline": 1})
        self.assertAlmostEqual(res["held_s_before_release"]["mean"], 0.875)
        self.assertAlmostEqual(res["held_s"], 0.5 + 0.25 + 1.0)  # from the window start, 1.0-1.25, 3.0 to the end
        self.assertAlmostEqual(res["held_share"], 1.75 / 4.0)
        self.assertIn("2 releases after a hold (0.500 /s), by reason cost 1, deadline 1", batch_log.render_vllm_holds(res))

    def test_dp_steps(self) -> None:
        """--dp-steps: the two engines' steps matched into 40 DP steps; engine 1's dummy at i = 20 rides in a
        decode-only DP step; engine 1 starts 0.2 ms behind until its 30 ms dummy, 3.8 ms ahead after it."""
        end = max(s["end"] for s in self.steps)
        dp = batch_log.vllm_dp_steps(self.steps, T0, end)
        self.assertEqual(dp["dp_steps"], 40)
        k = dp["kinds"]
        self.assertEqual(k["prompt"]["steps"], 4)
        self.assertEqual(k["decode_only"]["steps"], 36)
        self.assertEqual(k["idle"]["steps"], 0)
        self.assertAlmostEqual(k["prompt"]["mean_ms"]["mean"], 540.0)
        self.assertEqual(k["prompt"]["sum_prompt_tokens"]["p50"], 38000)
        self.assertEqual(k["prompt"]["max_prompt_tokens"]["p50"], 20000)
        self.assertEqual(k["prompt"]["engines_with_prompt"], {2: 4})
        self.assertEqual(k["decode_only"]["engines_dummy"], {0: 35, 1: 1})
        self.assertEqual(k["decode_only"]["sum_decode_rows"]["p50"], 303)
        self.assertEqual(k["decode_only"]["max_decode_rows"]["p50"], 152)
        starts = {d: k["prompt"]["last_to_start"][d] + k["decode_only"]["last_to_start"][d] for d in ("0", "1")}
        self.assertEqual(starts, {"0": 19, "1": 21})
        self.assertEqual(k["decode_only"]["longest"]["0"], 36)
        # decode-only DP steps: 35 at 303 rows and 34 ms, one at 152 rows (dummy on engine 1) and (34 + 30) / 2 ms
        f = dp["fits"]["decode_by_sum_rows"]
        self.assertEqual(f["n"], 36)
        self.assertAlmostEqual(f["b"], 2.0 / 151.0, places=9)
        self.assertAlmostEqual(f["rms"], 0.0, places=9)
        self.assertIsNone(dp["fits"]["prompt_by_sum_tokens"]["b"])  # every prompt DP step has the same tokens
        e1 = dp["engines"]["1"]
        self.assertEqual(e1["no_decode_row"], {"dummy": {"steps": 1, "per_s": 1 / (end - T0)}})
        self.assertEqual(e1["small"]["dummy"]["steps"], 1)
        self.assertEqual(dp["engines"]["0"]["no_decode_row"], {})
        self.assertEqual(dp["engines"]["0"]["prompt_fit"]["n"], 4)
        rw = dp["engines"]["0"]["row_weighted"]  # engine 0: 4 x 540 ms at 150 rows, 36 x 34 ms at 152 rows
        rows = 4 * 150 + 36 * 152
        self.assertEqual(rw["all"]["rows"], rows)
        self.assertAlmostEqual(rw["all"]["ms"], (4 * 150 * 540 + 36 * 152 * 34) / rows)
        self.assertAlmostEqual(rw["all"]["steps_per_s"], 1000.0 * rows / (4 * 150 * 540 + 36 * 152 * 34))
        self.assertAlmostEqual(rw["prompt"]["row_share"], 600 / rows)
        self.assertAlmostEqual(rw["decode_only"]["ms"], 34.0)
        self.assertEqual(rw["short"], {"below_ms": 20.0, "row_share": 0.0, "steps": 0})
        rw1 = batch_log.vllm_dp_steps(self.steps, T0, end, short_ms=35.0)["engines"]["1"]["row_weighted"]
        self.assertEqual(rw1["short"]["steps"], 36)  # 35 decode-only steps of 34 ms and the 30 ms dummy (0 rows)
        self.assertAlmostEqual(rw1["short"]["row_share"], 35 * 151 / (35 * 151 + 4 * 150))
        pt = batch_log.vllm_dp_steps(self.steps, T0, end, acceptance=2.0)["row_weighted_pooled"]
        rows_all = 4 * 150 + 36 * 152 + 4 * 150 + 35 * 151
        ms_all = 4 * 150 * 540 * 2 + 36 * 152 * 34 + 35 * 151 * 34
        self.assertEqual(pt["all"]["rows"], rows_all)
        self.assertAlmostEqual(pt["per_token"]["ms_per_token"], ms_all / rows_all / 2.0)
        self.assertAlmostEqual(pt["per_token"]["prompt_part"] + pt["per_token"]["decode_only_part"],
                               pt["per_token"]["ms_per_token"])
        self.assertNotIn("per_token", dp["row_weighted_pooled"])
        # the DP steps by their own kind (VLLM_DP_ROW_WEIGHTED_RULE): 4 prompt DP steps of 540 ms, 35 decode-only of
        # 34 ms at 303 rows and the dummy's of 32 ms at 152 rows
        dw = batch_log.vllm_dp_steps(self.steps, T0, end, acceptance=2.0)["row_weighted_dp_steps"]
        rp = dw["prompt"]["rows"]
        rd = 35 * 303 + 152
        self.assertEqual(dw["decode_only"]["rows"], rd)
        self.assertAlmostEqual(dw["prompt"]["ms"], 540.0)
        self.assertAlmostEqual(dw["decode_only"]["ms"], (35 * 303 * 34 + 152 * 32) / rd)
        self.assertAlmostEqual(dw["prompt"]["row_share"], rp / (rp + rd))
        self.assertAlmostEqual(dw["per_token"]["ms_per_token"], (rp * 540.0 + 35 * 303 * 34 + 152 * 32) / (rp + rd) / 2.0)
        self.assertNotIn("per_token", dp["row_weighted_dp_steps"])
        self.assertEqual(k["decode_only"]["sum_decode_rows_row_weighted"], (35 * 303 ** 2 + 152 ** 2) / rd)
        lo = batch_log.vllm_dp_steps(self.steps, T0, end, fit_max_ms=100.0)
        self.assertEqual(lo["fits"]["prompt_by_sum_tokens"]["n"], 0)  # 540 ms steps left out
        # decode_fit_max_ms bounds the decode-only fits alone: the 34 ms steps out at 33 ms, the 540 ms prompt steps in
        dlo = batch_log.vllm_dp_steps(self.steps, T0, end, decode_fit_max_ms=33.0)
        self.assertEqual((dlo["fits"]["decode_by_sum_rows"]["n"], dlo["fits"]["prompt_by_max_tokens"]["n"]), (1, 4))
        self.assertEqual(dlo["decode_fit_max_ms"], 33.0)
        # the largest engine's work weighted by the DP step's summed rows (STEP_SPLIT_MAX_RULE's x)
        self.assertEqual(k["decode_only"]["max_decode_rows_row_weighted"], (35 * 303 * 152 + 152 * 152) / rd)
        self.assertEqual(k["prompt"]["max_prompt_tokens_row_weighted"], 20000.0)
        cmd = [sys.executable, str(HERE / "batch_log.py"), "vllm-steps", str(FIXTURE), "--window", f"{T0},{end}",
               "--dp-steps"]
        done = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("DP steps (VLLM_DP_STEPS_RULE): 40 matched on engine 0", done.stdout)
        self.assertIn("| decode_by_sum_rows | 36 |", done.stdout)
        done = subprocess.run(cmd + ["--json"], capture_output=True, text=True)
        self.assertEqual(json.loads(done.stdout)["dp_steps"]["kinds"]["prompt"]["steps"], 4)
        plain = subprocess.run(cmd[:-1], capture_output=True, text=True)
        self.assertNotIn("DP steps", plain.stdout)  # without --dp-steps the output is unchanged

    def test_dp_steps_carried_view(self) -> None:
        """--dp-steps --carried-view (CARRIED_VIEW_RULE) on the fixture's DP steps: 4 prompt DP steps of 540 ms at 300
        rows and 38,000 prompt tokens (largest engine 20,000), 35 decode-only of 34 ms at 303 rows (152 + 151) and the
        dummy's of 32 ms at 152 rows (152 + 0); carried-compare of the view against itself is 0 in every bin."""
        import tempfile
        end = max(s["end"] for s in self.steps)
        cv = batch_log.vllm_dp_steps(self.steps, T0, end, carried=True)["carried_view"]
        self.assertNotIn("carried_view", batch_log.vllm_dp_steps(self.steps, T0, end))
        ms = 4 * 540 + 35 * 34 + 32
        self.assertAlmostEqual(cv["rows"]["all"]["time_weighted"], (4 * 540 * 300 + 35 * 34 * 303 + 32 * 152) / ms)
        self.assertAlmostEqual(cv["rows"]["decode-only"]["row_weighted"], (35 * 303 ** 2 + 152 ** 2) / (35 * 303 + 152))
        b = cv["balance"]
        self.assertEqual((b["passes"], b["ranks"]), (36, 2))
        self.assertAlmostEqual(b["mean_max_rows"], 152.0)
        self.assertAlmostEqual(b["mean_rank_rows"], (35 * 151.5 + 76) / 36)
        self.assertAlmostEqual(b["excess_rows_row_weighted"], (35 * 303 * 0.5 + 152 * 76) / (35 * 303 + 152))
        self.assertIsNone(b["fit_by_max_rows"]["b"])  # every decode-only DP step has 152 rows on its largest engine
        x = cv["extend"]
        self.assertEqual(x["passes"], 4)
        self.assertEqual(x["tokens_plain_mean"], 38000)
        self.assertEqual(x["tokens_row_weighted"], 38000)
        self.assertEqual(x["seconds_between"]["n"], 3)
        self.assertEqual([(z["lo"], z["passes"]) for z in cv["extend_bins"]["max_tokens"]], [(16384, 4)])
        self.assertEqual(cv["extend_bins"]["sum_tokens"][0]["row_share"], 1.0)
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "v.json"
            cmd = [sys.executable, str(HERE / "batch_log.py"), "vllm-steps", str(FIXTURE), "--window", f"{T0},{end}",
                   "--dp-steps", "--carried-view"]
            done = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIn("carried work (CARRIED_VIEW_RULE)", done.stdout)
            out.write_text(subprocess.run(cmd + ["--json"], capture_output=True, text=True, check=True).stdout)
            done = subprocess.run([sys.executable, str(HERE / "batch_log.py"), "carried-compare", "--a", str(out),
                                   "--b", str(out), "--labels", "X,Y", "--show"], capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIn("excess at X's served distribution: 0.00 ms a pass over 1.0000 of X's rows", done.stdout)
            bad = subprocess.run(cmd[:-2] + ["--carried-view"], capture_output=True, text=True)
            self.assertEqual(bad.returncode, 2)
            self.assertIn("--carried-view needs --dp-steps", bad.stderr)


    def test_e2e_decompose_vllm_step_log(self) -> None:
        """e2e_decompose.py --engine vllm --vllm-step-log: the stats-line run (fixtures/engine-logs/vllm-dp2-stats-
        lines.log, as test_engine_logs.py reads it) with the per-step parts over the given window; refused for another
        engine."""
        import tempfile
        vll = HERE / "fixtures" / "engine-logs" / "vllm-dp2-stats-lines.log"
        end = max(s["end"] for s in self.steps)
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "v.json"
            iso = lambda t: __import__("datetime").datetime.fromtimestamp(t, __import__("datetime").timezone.utc  # noqa: E731
                                                                         ).strftime("%Y-%m-%dT%H:%M:%S.%f")
            cmd = [sys.executable, str(HERE / "e2e_decompose.py"), "--engine", "vllm", "--log", str(vll),
                   "--log-utc-offset=-05:00", "--window", f"{iso(T0)},{iso(end)}", "--vllm-step-log", str(FIXTURE),
                   "--out-json", str(out)]
            done = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            v = json.loads(out.read_text())[0]
            vs = v["vllm_steps"]
            self.assertEqual(vs["window_source"], "the run's window")
            self.assertEqual(vs["ranks"]["0"]["kinds"]["prompt"]["steps"], 4)
            self.assertIn("engine1: prompt 2.2 s (4 steps, mean 540.0 ms), decode-only 1.2 s (35 steps", done.stdout)
            done = subprocess.run([sys.executable, str(HERE / "e2e_decompose.py"), "--log", str(vll), "--vllm-step-log",
                                   str(FIXTURE), "--out-json", str(out)], capture_output=True, text=True)
            self.assertEqual(done.returncode, 2)
            self.assertIn("--vllm-step-log reads vLLM's per-step records (--engine vllm)", done.stderr)


class CarriedViewTest(unittest.TestCase):
    def test_synthetic_passes(self) -> None:
        """carried_view on hand-made passes: four extend passes whose prompt tokens follow their rows (the row-weighted
        mean exceeds the plain one by cov / mean rows), spaced 1, 2 and 4 s; two decode-only passes on 4 ranks."""
        ext = [(0.0, 100, 10), (1.0, 300, 30), (3.0, 200, 20), (7.0, 400, 40)]
        ps = [{"kind": "extend", "ms": 500.0 + t, "t0": t0, "T": t, "Tmax": t // 2, "R": r, "Rmax": r, "n": 4}
              for t0, t, r in ext]
        ps += [{"kind": "decode-only", "ms": 30.0, "t0": 0.5, "T": 0, "Tmax": 0, "R": 400, "Rmax": 120, "n": 4},
               {"kind": "decode-only", "ms": 40.0, "t0": 0.6, "T": 0, "Tmax": 0, "R": 400, "Rmax": 100, "n": 4},
               {"kind": "decode-only", "ms": 5000.0, "t0": 0.7, "T": 0, "Tmax": 0, "R": 400, "Rmax": 400, "n": 4}]
        cv = batch_log.carried_view(ps, 10.0, fit_max_ms=1000.0)
        x = cv["extend"]
        self.assertAlmostEqual(x["tokens_plain_mean"], 250.0)
        self.assertAlmostEqual(x["tokens_row_weighted"], (1000 + 9000 + 4000 + 16000) / 100)
        self.assertAlmostEqual(x["cov_over_mean_rows"], 300.0 - 250.0)
        self.assertAlmostEqual(x["r_tokens_rows"], 1.0)
        self.assertAlmostEqual(x["prompt_tokens_per_s"], 100.0)
        self.assertEqual(x["seconds_between"]["n"], 3)
        self.assertEqual(x["fit_tokens_by_seconds"]["n"], 3)
        # S 1, 2, 4 s against R 30, 20, 40: cov 20 / 3, mean R 30
        self.assertAlmostEqual(x["cov_seconds_rows_over_mean_rows"], 20.0 / 3 / 30)
        self.assertAlmostEqual(x["r_seconds_rows"], (20.0 / 3) / ((14.0 / 9) ** 0.5 * (200.0 / 3) ** 0.5))
        b = cv["balance"]  # the 5,000 ms pass is left out of the balance (fit_max_ms)
        self.assertEqual(b["passes"], 2)
        self.assertAlmostEqual(b["max_over_mean"], 110.0 / 100.0)
        self.assertAlmostEqual(b["excess_rows_row_weighted"], 10.0)
        self.assertAlmostEqual(cv["rows"]["decode-only"]["time_weighted"], 400.0)
        bins = {z["lo"]: z for z in cv["extend_bins"]["sum_tokens"]}
        self.assertEqual(list(bins), [0])
        self.assertAlmostEqual(bins[0]["ms_row_weighted"], sum((500 + t) * r for _, t, r in ext) / 100)
        self.assertEqual(bins[0]["S_mean"], 7.0 / 3)
        c = batch_log.carried_compare([cv], [batch_log.carried_view([dict(p, ms=p["ms"] - 10) for p in ps], 10.0,
                                                                    fit_max_ms=1000.0)], "sum_tokens")
        self.assertAlmostEqual(c["excess_at_a_ms"], 10.0)
        self.assertAlmostEqual(c["excess_at_b_ms"], 10.0)
        self.assertAlmostEqual(c["distribution_at_a_prices_ms"], 0.0)
        self.assertAlmostEqual(c["a_share_covered"], 1.0)
        # B's passes weighted to the heavy end: its row shares move, the excess at either distribution stays 10 ms
        # and the distribution's part is A's ms at A's shares less at B's
        two = batch_log.carried_view(ps, 10.0, fit_max_ms=1000.0, edges=dict(batch_log.CARRIED_EDGES,
                                                                              sum_tokens=(0, 250, 1000)))
        lo = [p for p in ps if p["kind"] != "extend" or p["T"] < 250]
        hi = [dict(p, R=p["R"] * 3) for p in ps if p["kind"] == "extend" and p["T"] >= 250]
        other = batch_log.carried_view([dict(p, ms=p["ms"] - 10) for p in lo + hi], 10.0, fit_max_ms=1000.0,
                                       edges=dict(batch_log.CARRIED_EDGES, sum_tokens=(0, 250, 1000)))
        c2 = batch_log.carried_compare([two], [other], "sum_tokens")
        self.assertAlmostEqual(c2["excess_at_a_ms"], 10.0)
        self.assertAlmostEqual(c2["excess_at_b_ms"], 10.0)
        a_lo, a_hi = (600 + 700) / 2, (800 + 900) / 2  # A's mean ms in each bin (ms = 500 + T)
        wa, wb = 30 / 100, 30 / (30 + 210)  # the low bin's row share: A's rows 10 + 20 of 100, B's of 30 + 210
        self.assertAlmostEqual(c2["distribution_at_a_prices_ms"], (wa - wb) * (a_lo - a_hi))
        self.assertEqual(c2["difference_fit"]["n"], 2)


class HoldReplayTest(unittest.TestCase):
    def test_intervals_replayed_under_a_time_held_gate(self) -> None:
        """hold_replay on hand-made passes: interval A (a 500 ms extend pass, 4 decode-only passes of 50 ms at 100 rows,
        the next extend pass with 1,000 tokens at 100 rows, S 0.7 s) and B (4 of 100 ms at 200 rows, 2,000 tokens at
        200 rows, S 0.9 s), then one interval with a 5,000 ms stall and two back-to-back extend passes (left out).
        Count gate (floor 4): both as recorded. Held 800 ms, floor 4: A's gathers read 500, 550, ..., 800 ms at its
        7th decode-only pass (3 more at its mean), S' 0.85 s, 1,000 x 850 / 700 tokens; B reads 800 ms at its 4th
        and stays. Held 650 ms, floor 1: A stays at 4 (650 ms), B opens after 3 (700 ms), S' 0.8 s, 2,000 x 8 / 9."""
        ps, t = [], 0.0

        def add(kind, ms, T=0, R=0):
            nonlocal t
            ps.append({"kind": kind, "ms": ms, "t0": t, "T": T, "Tmax": T, "R": R, "Rmax": R, "n": 1})
            t += ms / 1e3
        add("extend", 500.0, 500, 100)
        for _ in range(4):
            add("decode-only", 50.0, R=100)
        add("extend", 500.0, 1000, 100)
        for _ in range(4):
            add("decode-only", 100.0, R=200)
        add("extend", 500.0, 2000, 200)
        add("decode-only", 5000.0, R=200)
        add("extend", 500.0, 2000, 200)
        add("extend", 500.0, 2000, 200)
        hold = {"holds": [("h800", 800.0, None), ("h650", 650.0, 1)], "floor": 4, "mix_slope_ms": 0.001,
                "acceptance": 2.0}
        hr = batch_log.carried_view(ps, 10.0, fit_max_ms=1000.0, hold=hold)["hold_replay"]
        self.assertEqual(hr["left_out"], {"stall": 1, "no_decode": 1})
        c = hr["count"]
        self.assertEqual(c["intervals"], 2)
        self.assertAlmostEqual(c["decode_only_between"], 4.0)
        self.assertAlmostEqual(c["seconds_between"]["mean"], 0.8)
        self.assertAlmostEqual(c["tokens_plain_mean"], 1500.0)
        self.assertAlmostEqual(c["tokens_row_weighted"], (1000 * 100 + 2000 * 200) / 300)
        self.assertAlmostEqual(c["extend_share_of_rows"], 300 / 1500)
        p0 = (4 * 50 * 100 + 4 * 100 * 200 + 500 * 100 + 500 * 200) / (2.0 * 1500)
        self.assertAlmostEqual(c["ms_per_token"], p0)
        self.assertAlmostEqual(c["prompt_wait_s"], (0.7 ** 2 + 0.9 ** 2) / (2 * 1.6))
        h800, h650 = hr["holds"]
        self.assertEqual((h800["floor"], h650["floor"]), (4, 1))
        self.assertAlmostEqual(h800["decode_only_between"], (7 + 4) / 2)
        self.assertAlmostEqual(h800["seconds_between"]["mean"], (0.85 + 0.9) / 2)
        ta = 1000 * 850 / 700
        self.assertAlmostEqual(h800["tokens_plain_mean"], (ta + 2000) / 2)
        p800 = (7 * 50 * 100 + 4 * 100 * 200 + (500 + 0.001 * (ta - 1000)) * 100 + 500 * 200) / (2.0 * 1800)
        self.assertAlmostEqual(h800["ms_per_token"], p800)
        self.assertAlmostEqual(h800["d_ms_per_token"], p800 - p0)
        self.assertAlmostEqual(h650["decode_only_between"], (4 + 3) / 2)
        tb = 2000 * 800 / 900
        self.assertAlmostEqual(h650["tokens_row_weighted"], (1000 * 100 + tb * 200) / 300)
        p650 = (4 * 50 * 100 + 3 * 100 * 200 + 500 * 100 + (500 + 0.001 * (tb - 2000)) * 200) / (2.0 * 1300)
        self.assertAlmostEqual(h650["ms_per_token"], p650)
        # the change splits exactly into the extend share of rows, the decode-only and the extend pass
        for h in (h800, h650):
            self.assertAlmostEqual(sum(h["d_parts"].values()), h["d_ms_per_token"])
        # the count gate at 5 rounds: A 0.75 s, B 1.0 s; h800's mean 0.875 s is the count at 5's, so its reference is
        # the count at 5's ms a token
        self.assertEqual([c["floor"] for c in hr["count_by_floor"]], list(range(4, 11)))
        self.assertAlmostEqual(hr["count_by_floor"][1]["seconds_mean"], 0.875)
        c5 = (5 * 50 * 100 + 5 * 100 * 200 + (500 + 0.001 * (1000 * 750 / 700 - 1000)) * 100
              + (500 + 0.001 * (2000 * 1000 / 900 - 2000)) * 200) / (2.0 * 1800)
        self.assertAlmostEqual(hr["count_by_floor"][1]["ms_per_token"], c5)
        self.assertAlmostEqual(h800["count_at_same_interval_ms_per_token"], c5)
        self.assertAlmostEqual(h800["d_vs_count_at_same_interval"], p800 - c5)
        # match: the smallest hold whose mean interval reaches the count's 0.8 s; floor 1 steps from 0.775 s (A at
        # 5 passes, B at 3, holds to 700 ms) to 0.85 s (A at 6, B at 4) just above 700 ms
        m = batch_log.hold_replay(ps, [("m", "match", 1)], floor=4, mix_slope_ms=0.001, acceptance=2.0,
                                  fit_max_ms=1000.0)["holds"][0]
        self.assertTrue(700.0 < m["hold_ms"] <= 700.02, m["hold_ms"])
        self.assertAlmostEqual(m["seconds_between"]["mean"], 0.85)
        # the cap holds the carried tokens: 1,100 summed tokens caps B always and A once held
        capped = batch_log.hold_replay(ps, [("h800", 800.0, None)], floor=4, mix_slope_ms=0.001, acceptance=2.0,
                                       cap=1100, fit_max_ms=1000.0)
        self.assertEqual((capped["count"]["capped"], capped["holds"][0]["capped"]), (1, 2))
        self.assertAlmostEqual(capped["holds"][0]["tokens_plain_mean"], 1100.0)
        self.assertIn("hold 800 ms, floor 4", batch_log.render_hold_replay(hr, "t"))
        # a list of holds (one per extend slope) gives a list of replays
        two = batch_log.carried_view(ps, 10.0, fit_max_ms=1000.0, hold=[hold, dict(hold, mix_slope_ms=0.002)])
        self.assertEqual([x["mix_slope_ms"] for x in two["hold_replay"]], [0.001, 0.002])
        self.assertAlmostEqual(two["hold_replay"][0]["holds"][0]["ms_per_token"], p800)
        with self.assertRaises(ValueError):
            batch_log.hold_replay(ps, [], mix_slope_ms=None, acceptance=2.0)


if __name__ == "__main__":
    if sys.argv[1:] == ["--write-fixture"]:
        FIXTURE.write_text(build_fixture())
        sys.exit(0)
    unittest.main()


class PhaseMarksTest(unittest.TestCase):
    """--phase-marks: synthetic decode-only steps of 10 ms, 12 ms when they start inside a 100 ms read that begins
    every 0.5 s (gpu_admission.py samples: t, cost_ms), and prompt and dummy steps that the rule leaves out."""

    def test_reads_slow_steps(self) -> None:
        import gzip
        import tempfile
        marks = [{"t": T0 + 0.5 * k, "cost_ms": 100.0} for k in range(21)]
        steps, t = [], T0
        while t < T0 + 10.0:
            inside = (t - T0) % 0.5 <= 0.1
            ms = 12.0 if inside else 10.0
            steps.append({"dp": 0, "i": len(steps), "start": t, "end": t + ms / 1e3, "gpu_ms": ms, "ctx_reqs": 0,
                          "ctx_tokens": 0, "gen_reqs": 7, "gen_tokens": 21, "dummy": 0, "read": t + ms / 1e3})
            t += ms / 1e3
        steps.append({"dp": 0, "i": 9999, "start": T0 + 0.01, "end": T0 + 0.5, "gpu_ms": 490.0, "ctx_reqs": 1,
                      "ctx_tokens": 4000, "gen_reqs": 7, "gen_tokens": 21, "dummy": 0, "read": T0 + 0.5})
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "samples.jsonl.gz"
            with gzip.open(p, "wt") as fh:
                fh.write("".join(json.dumps(m) + "\n" for m in marks))
            got = batch_log.read_phase_marks(str(p))
            self.assertEqual(len(got), 21)
            self.assertAlmostEqual(got[0][1], 0.1)
            r = batch_log.vllm_phase_marks(steps, got, T0, T0 + 10.0, bin_s=0.05)
            lease = Path(d) / "lease-status-during.txt"
            lease.write_text("=== 2027-01-15T08:00:00.000Z\ngpu 0: busy\n=== 2027-01-15T08:00:05.000Z\n")
            self.assertEqual([x[0] for x in batch_log.read_phase_marks(str(lease))],
                             [1800000000.0, 1800000005.0])
        self.assertAlmostEqual(r["period_s"], 0.5)
        self.assertAlmostEqual(r["read"]["diff_ms"], 2.0)
        self.assertEqual(r["read"]["inside"]["rows_mean"], 7)
        self.assertAlmostEqual(r["bins"][0]["ms_mean"], 12.0)
        self.assertAlmostEqual(r["bins"][-1]["ms_mean"], 10.0)
        self.assertEqual(r["steps"], len(steps) - 1)
        text = batch_log.render_vllm_phase_marks("adm", r)
        self.assertIn("inside - outside +2.000 ms", text)


def test_observer_local_delayed_results_and_reuse(tmp_path):
    # Run the producer's own local-executor example. Its ordinary stand-in has no DP group.
    spec = importlib.util.spec_from_file_location("producer", HOOK.parents[2] / "test_vllm_step_record.py")
    producer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(producer)
    files = producer.EVENT_FAKE.copy()
    files["vllm/distributed/parallel_state.py"] += "\n        def get_dp_group(): return type('Group', (), {'rank_in_group': 0})\n"
    init = """
worker.execute_model(NS(num_scheduled_tokens={"init": 2}, total_num_scheduled_tokens=2, iteration_details=None))
worker.sample_tokens(None)
worker.execute_model(NS(num_scheduled_tokens={}, total_num_scheduled_tokens=0, iteration_details=None))
"""
    empty = """
scheduler.batch = NS(num_scheduled_tokens={}, total_num_scheduled_tokens=0, iteration_details=None,
                     scheduled_new_reqs=[], preempted_req_ids=None)
batch = scheduler.schedule()
worker.execute_model(batch)
scheduler.update_from_output(batch, NS(req_ids=[], sampled_token_ids=[], groups={},
                                      num_drafted_tokens_per_req=None, num_verified_tokens_per_req=None))
"""
    driver = producer.EVENT_SETUP + init + empty + producer.EVENT_DRIVER.removeprefix(producer.EVENT_SETUP)
    run = producer.StepRecordHookTest().run_driver(tmp_path, "1", files, driver, events=True)
    assert run.returncode == 0, run.stderr
    (tmp_path / "server.stdout.log").write_text(run.stdout)
    (tmp_path / "aiperf").mkdir()
    (tmp_path / "aiperf/profile_export.jsonl").write_text(json.dumps(dict(metadata=dict(
        x_request_id="first", request_start_ns=1, request_end_ns=2, benchmark_phase="warmup"))))
    out = tmp_path / "requests"
    summary = batch_log.vllm_observer_join(tmp_path, tmp_path, 1, 6, [("sending", 3, 10**19)], out)
    a, b, replacement = [json.loads(l) for l in out.read_text().splitlines()]
    assert summary["counts"]["empty_schedules"] == 1
    assert summary["ranks"][0]["startup_timers"] == summary["ranks"][0]["startup_empty"] == 1
    assert a["client"]["x_request_id"] == "first" and a["group"] == "warmup"
    assert a["cache"] == [5, 0, 3]
    assert a["exposure"]["M"]["rows"] == 1 and a["exposure"]["P"]["prompt"] == 3
    assert a["totals"]["emitted"] == 3 and a["totals"]["clipped"] == 2
    assert a["totals"]["drafted"] == 5 and a["totals"]["verified"] == 4
    assert b["key"] != replacement["key"] and b["rid"] == replacement["rid"] == "b"
    assert b["totals"]["missing_emitted"] == 2 and "emitted" not in b["totals"]
    assert b["totals"]["prompt"] == 4 and not replacement["exposure"]
    assert summary["counts"]["joined_timers"] == 3 and summary["counts"]["terminal_rids"] == 1


def _observer_point(point, startup=False):
    """Four synchronized indices. One warmup, a cached prompt, mixed on a peer, decode across the cutoff."""
    h = hook()
    root = point / "aiperf"
    root.mkdir()
    (root / "aiperf.log").write_text("PhaseRecordsStats(phase=CreditPhase.PROFILING, start_ns=1000000000000, "
                                     "sent_end_ns=1003004000000, requests_end_ns=1004000000000)\n")
    windows = dict(warmup=dict(start_ns=998_000_000_000, end_ns=999_900_000_000),
                   profiling=dict(start_ns=1000_000_000_000, end_ns=1004_000_000_000))
    metrics = dict(counter=dict(type="counter", series=[dict(endpoint_url="engine", stats=dict(total=0))]))
    (root / "server_metrics_export.json").write_text(json.dumps(dict(
        summary=dict(phase_time_ranges=windows), metrics=metrics, warmup_metrics=metrics)))
    xid = "12345678-1234-4321-8901-123456789abc"
    exports = [dict(metadata=dict(x_request_id=xid, request_start_ns=1000_000_000_000,
                                  request_end_ns=1003_007_000_000),
                    metrics=dict(input_sequence_length=dict(value=8), usage_prompt_cache_read_tokens=dict(value=5),
                                 output_sequence_length=dict(value=6), time_to_first_token=dict(value=1005))),
               dict(metadata=dict(x_request_id="warm", benchmark_phase="warmup",
                                  request_start_ns=998_000_000_000, request_end_ns=999_500_000_000)),
               dict(metadata=dict(x_request_id="error"), error="HTTP 500")]
    (root / "profile_export.jsonl").write_text("".join(json.dumps(e) + "\n" for e in exports))
    lines, streams = [], {}
    for dp in range(8):
        mono = 0

        def emit(role, phase, **kw):
            nonlocal mono
            stream = streams.setdefault((dp, role), [])
            seq = len(stream) + 1
            mono += 2
            if phase == "send":
                kw["start_ns"] = mono - 1
            stream.append(dict(v=1, role=role, pid=10 * dp + (1 if role == "core" else 2), dp=dp, seq=seq,
                               mono_ns=mono, wall_ns=10**18 + mono, phase=phase, dropped=0, **kw))
            return seq

        emit("core", "open")
        emit("worker", "open")
        if startup and dp in (0, 2):
            # Nested execute/sample pairs and cleanup share one enclosing compile RPC.
            for n in (2, 6):
                dispatch = emit("worker", "dispatch", dummy=False, b=None, rpc=7, requests=1, tokens=n)
                emit("worker", "timer", i=None, rpc=7, sample_rpc=7, b=dispatch, dummy=False)
            emit("worker", "dispatch", dummy=False, b=None, rpc=7, requests=0, tokens=0)
        lines.append(h.ANCHOR_LINE.format(dp=dp, wall=998., sync_us=20, pid=10 * dp + 2))
        rid = "chatcmpl-" + xid + "-0" if dp == 0 else f"server-{dp}"
        if dp < 3:
            receive = emit("core", "receive", rid=rid, external="warm" if dp == 2 else None, client=0)
            key = emit("core", "add", rid=rid, client=0, previous=None, receive=receive, prompt=8 if not dp else 3)
        replies, devices = [], []
        for i, t in enumerate((999, 1001, 1002, 1003)):
            rpc = 71 + 10 * i
            real = i in {0: (1, 2, 3), 1: (2,), 2: (0,)}.get(dp, ())
            prefill = real and (dp != 0 or i == 1)
            n = 3 if prefill else 6 if real else 0
            b = None
            if real:
                ctx = (5, 8, 11)[i - 1] if dp == 0 else 0
                cache = [ctx, 0, 3] if prefill else None
                b = emit("core", "schedule", rows=[[key, ctx, n, prefill, 0 if prefill else 5, 0]],
                         admitted=[[key, 0, 0, cache]] if prefill else [], preempted=[])
            emit("core", "send", method="execute_model" if real else "execute_dummy_batch", rpc=rpc, b=b)
            dispatch = emit("worker", "dispatch", dummy=not real, b=None, rpc=rpc, requests=int(real), tokens=n)
            if real:
                emit("core", "send", method="sample_tokens", b=b, rpc=rpc + 4)
                replies.append(rpc + 4)
                raw, after = (1, 1) if prefill else (3, 3) if i == 2 else (4, 2)
                reason = "STOP" if dp or i == 3 else None
                if startup and dp == 2:
                    # An empty schedule goes out before the previous result comes back.
                    emit("core", "schedule", rows=[], admitted=[], preempted=[])
                    emit("core", "send", method="execute_model", rpc=rpc + 5, b=None)
                emit("core", "result", b=b, get_ns=[1, 2], extra=[],
                     rows=[[key, None if prefill else 5, None if prefill else 4, raw, after, after, reason, cache]])
            emit("worker", "timer", i=i, rpc=rpc, sample_rpc=rpc + 4 if real else None, b=dispatch, dummy=not real,
                 graph=["FULL", 1, n, 2, 12] if real else None)
            if startup and dp == 2 and real:
                emit("worker", "dispatch", dummy=False, b=None, rpc=rpc + 5, requests=0, tokens=0)
                emit("core", "result", b=None, rows=[], extra=[], get_ns=[3, 4])
            lo = t * 10**9 + dp * 100_000
            ms = 10 if dp == 0 else 18
            devices.append(dict(i=i, start_ns=lo, end_ns=lo + ms * 10**6))
            lines.append(h.STEP_LINE.format(dp=dp, i=i, start=lo / 1e9, end=lo / 1e9 + ms / 1000, gpu_ms=ms,
                                            ctx_reqs=int(prefill), ctx_tokens=n if prefill else 0,
                                            gen_reqs=int(real and not prefill), gen_tokens=0 if prefill else n,
                                            dummy=int(not real), read=1004.))
        for rpc in reversed(replies):
            emit("worker", "output", rpc=rpc)
        for device in devices:
            emit("worker", "device", **device)
        for role in ("worker", "core"):
            emit(role, "close", pending=[], active=False, live=0, intake=0, batches=0, windows=0, ready=0,
                 missing_timers=2 if startup and role == "worker" and dp in (0, 2) else 0)
    (point / "server.stdout.log").write_text("\n".join(lines))
    return streams


def _write_observer_streams(point, streams):
    for (dp, role), rows in streams.items():
        path = point / f"events-{dp}-{rows[0]['pid']}.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def _join_events(point, streams, *options):
    _write_observer_streams(point, streams)
    return batch_log.request_work_main([str(point), "--engine", "vllm", "--ranks", "8", "--verify-rows", "6",
                                        "--events-dir", str(point), "--requests-out",
                                        str(point / "requests"), "--batches-out", str(point / "batches"), *options])


def _drained_prefix(point):
    streams = _observer_point(point, startup=True)
    streams[0, "core"][-1].update(phase="finish", rows=[], reason="FINISHED_ABORTED")
    profile = point / "aiperf/profile_export.jsonl"
    profile.write_text("".join(profile.read_text().splitlines(True)[:2]))
    return streams


def test_observer_qualified_prefix(tmp_path, capsys):
    import pytest
    streams = _drained_prefix(tmp_path)
    with pytest.raises(SystemExit):
        _join_events(tmp_path, streams)
    assert "missing close" in capsys.readouterr().err
    assert _join_events(tmp_path, streams, "--qualified-prefix") == 0
    got = json.loads(capsys.readouterr().out)
    assert got["counts"]["uncertified_cores"] == 1
    assert not got["ranks"]["0"]["core_close"] and got["ranks"]["1"]["core_close"]
    assert got["coverage"]["sending"]["dummies"] == 20
    req = json.loads((tmp_path / "requests").read_text().splitlines()[0])
    assert req["spans"] == [[2, 4]] and req["draws"] == [3, 4]
    assert req["handed"] == req["kept"] == [3, 2]
    assert req["chunks"][0][:3] == [1, 5, 3]


def test_observer_prefix_requires_independent_closure_and_unique_links(tmp_path, capsys):
    import pytest
    for i, (role, phase, changes, message) in enumerate([
        ("worker", "close", None, "missing close"),
        ("core", "finish", None, "missing close"),
        ("core", "finish", dict(wall_ns=1004000000000), "missing close"),
        ("core", "finish", dict(dropped=1), "drops"),
        ("core", "result", dict(seq=55), "sequence"),
        ("core", "add", dict(previous=1), "ambiguous receive"),
        ("core", "receive", dict(external="warm"), "ambiguous client"),
        ("core", "result", dict(rows=[]), "result membership"),
    ]):
        point = tmp_path / str(i)
        point.mkdir()
        streams = _drained_prefix(point)
        rows = streams[0, role]
        row = next(r for r in rows if r["phase"] == phase)
        if changes is None:
            rows.remove(row)
        else:
            row.update(changes)
        with pytest.raises(SystemExit):
            _join_events(point, streams, "--qualified-prefix")
        assert message in capsys.readouterr().err
        assert not (point / "requests").exists()


def test_observer_indexed_exposure(tmp_path, capsys):
    streams = _observer_point(tmp_path)
    assert _join_events(tmp_path, streams) == 0
    got = json.loads(capsys.readouterr().out)
    assert got["rounds"]["warmup/P"]["prompt"] == 3
    assert got["rounds"]["sending/M"]["rows"] == 1 and got["rounds"]["sending/M"]["prompt"] == 3
    assert got["counts"]["joined_timers"] == 32 and got["counts"]["output"] == 5
    assert got["unmatched_exports"] == {"profiling_error": 1}
    assert got["groups"]["unmatched"]["prompt"] == 3 and got["groups"]["warmup"]["requests"] == 1
    a, other, warm = [json.loads(l) for l in (tmp_path / "requests").read_text().splitlines()]
    assert a["bridge"] == "chatcmpl/rid" and a["group"] == "drain"
    assert a["graphs"] == {"FULL": 3} and a["totals"]["context_sum"] == 24
    assert a["totals"]["clipped"] == 2 and a["totals"]["emitted"] == 6
    assert a["totals"]["computed"] == 3 and a["totals"]["local"] == 5
    assert a["exposure"]["P"]["chunk_ms"] == 17 and a["exposure"]["P"]["after_first_ns"] == 5_000_000
    assert a["exposure"]["M"]["row_ms"] == 17 and a["exposure"]["D"]["row_ms"] == 17
    assert a["exposure"]["D"]["sending_ns"] == 4_000_000 and a["exposure"]["D"]["grace_ns"] == 6_000_000
    assert a["exposure"]["D"]["client_ns"] == 7_000_000
    detail = [json.loads(l) for l in (tmp_path / "batches").read_text().splitlines()]
    assert [(r["timer"]["wire"], r["timer"]["sample"], r["timer"]["i"]) for r in detail[:3]] == [
        (81, 85, 1), (91, 95, 2), (101, 105, 3)]
    assert detail[1]["timer"]["graph"] == ["FULL", 1, 6, 2, 12]


def test_observer_startup_before_dummy_and_real(tmp_path, capsys):
    streams = _observer_point(tmp_path, startup=True)
    assert _join_events(tmp_path, streams) == 0
    got = json.loads(capsys.readouterr().out)
    for dp in ("0", "2"):
        assert got["ranks"][dp] == dict(startup_timers=2, startup_empty=1, timers=4, pending=[])
    assert got["counts"]["joined_timers"] == 32 and got["counts"]["empty_schedules"] == 1
    assert got["rounds"]["warmup/P"]["prompt"] == 3
    assert got["groups"]["warmup"]["emitted"] == 1
    batches = [json.loads(line) for line in (tmp_path / "batches").read_text().splitlines()]
    assert [(b["dp"], b["timer"]["i"]) for b in batches] == [(0, 1), (0, 2), (0, 3), (1, 2), (2, 0)]


def test_observer_startup_rejects_unexplained_loss(tmp_path, capsys):
    import pytest
    for j, (role, phase, changes, message) in enumerate([
        ("worker", "close", dict(missing_timers=1), "missing_timers"),
        ("worker", "close", dict(missing_timers=3), "missing_timers"),
        ("core", "close", dict(missing_timers=2), "missing_timers"),
        ("worker", "timer", dict(i=0), "startup"),
        ("worker", "timer", dict(sample_rpc=8), "startup"),
        ("worker", "timer", dict(b=42), "dispatch/timer"),
        ("core", "send", dict(start_ns=12), "startup"),
        ("core", "send", dict(rpc=7), "dispatch/timer"),
        ("worker", "dispatch", dict(dropped=1), "drops"),
    ]):
        point = tmp_path / str(j)
        point.mkdir()
        streams = _observer_point(point, startup=True)
        next(r for r in streams[0, role] if r["phase"] == phase).update(changes)
        with pytest.raises(SystemExit):
            _join_events(point, streams)
        assert message in capsys.readouterr().err, j
        assert not (point / "requests").exists() and not (point / "batches").exists()


def test_observer_loss_after_startup(tmp_path, capsys):
    import pytest
    for case in ("timer", "result", "rpc"):
        point = tmp_path / case
        point.mkdir()
        streams = _observer_point(point, startup=True)
        worker, core = streams[2, "worker"], streams[2, "core"]
        if case == "timer":
            # A real sample lost its timer. The observer still counts the null index at close.
            next(r for r in worker if r["phase"] == "timer" and r["i"] == 0)["i"] = None
            worker[-1]["missing_timers"] += 1
            message = "dispatch/timer"
        elif case == "result":
            core.remove(next(r for r in core if r["phase"] == "result" and r["b"] is None))
            for seq, row in enumerate(core, 1):
                row["seq"] = seq
            message = "incomplete empty"
        else:
            next(r for r in worker if r["phase"] == "dispatch" and r["dummy"])["rpc"] = 76
            message = "invalid worker dispatch RPC"
        with pytest.raises(SystemExit):
            _join_events(point, streams)
        assert message in capsys.readouterr().err
        assert not (point / "requests").exists() and not (point / "batches").exists()


def test_observer_unread_tail(tmp_path, capsys):
    streams = _observer_point(tmp_path)
    worker = streams[7, "worker"]
    del worker[-2]
    worker[-1]["seq"] -= 1
    worker[-1]["pending"] = [3]
    log = tmp_path / "server.stdout.log"
    log.write_text("\n".join(log.read_text().splitlines()[:-1]))
    assert _join_events(tmp_path, streams) == 0
    got = json.loads(capsys.readouterr().out)
    assert got["incomplete_indices"] == got["counts"]["pending"] == 1
    assert got["exposure"]["drain/untimed"] == {"rows": 1, "gen_tokens": 6}
    assert "sending/D" not in got["rounds"]


def test_observer_rejects_loss_and_ambiguity(tmp_path, capsys):
    import pytest
    for j, (dp, role, phase, changes, message) in enumerate([
        (0, "core", "close", dict(dropped=1), "drops"),
        (3, "worker", "close", None, "missing close"),
        (0, "core", "close", dict(live=1), "partial close"),
        (1, "worker", "open", dict(v=2), "identity"),
        (2, "worker", "timer", dict(seq=99), "sequence"),
        (0, "worker", "timer", dict(i=None), "dispatch/timer"),
        (1, "worker", "timer", dict(i=1), "dispatch/timer"),
        (0, "worker", "timer", dict(rpc=77), "dispatch/timer"),
        (2, "worker", "timer", dict(b=1), "dispatch/timer"),
        (2, "worker", "timer", dict(sample_rpc=77), "unmatched output"),
        (0, "worker", "device", dict(start_ns=999_001_000_000), "disagrees with stdout"),
        (0, "core", "send", dict(rpc=70), "unmatched dispatch"),
        (0, "worker", "output", dict(rpc=91), "unmatched output"),
        (0, "core", "result", dict(rows=[]), "result membership"),
        (0, "core", "schedule", dict(rows=[[3, 5, 4, True, 0, 0]]), "differs from dispatch"),
        (2, "worker", "timer", dict(graph=["FULL", 2, 6, 2, 12]), "graph input"),
        (0, "core", "add", dict(receive=4), "ambiguous receive"),
        (0, "core", "receive", dict(external="warm"), "ambiguous client route"),
        (1, "core", "receive", dict(external="warm"), "ambiguous client route"),
    ]):
        point = tmp_path / str(j)
        point.mkdir()
        streams = _observer_point(point)
        rows = streams[dp, role]
        row = next(r for r in rows if r["phase"] == phase)
        if changes is None:
            rows.remove(row)
        else:
            row.update(changes)
        with pytest.raises(SystemExit):
            _join_events(point, streams)
        assert message in capsys.readouterr().err, j
        assert not (point / "requests").exists() and not (point / "batches").exists()


def test_observer_missing_fields_and_export_collision(tmp_path, capsys):
    import pytest
    streams = _observer_point(tmp_path)
    worker = streams[0, "worker"]
    worker.remove(next(r for r in worker if r["phase"] == "output"))
    for seq, row in enumerate(worker, 1):
        row["seq"] = seq
        if row["phase"] == "timer" and row["i"] == 2:
            del row["graph"]
    profile = tmp_path / "aiperf/profile_export.jsonl"
    first = profile.read_text().splitlines()[0]
    with profile.open("a") as f:
        print(first, file=f)
    with pytest.raises(SystemExit):
        _join_events(tmp_path, streams)
    assert "ambiguous exported ID" in capsys.readouterr().err
    records = [json.loads(line) for line in profile.read_text().splitlines()[:-1]]
    records[0]["metadata"]["was_cancelled"] = True
    profile.write_text("".join(json.dumps(r) + "\n" for r in records))
    assert _join_events(tmp_path, streams) == 0
    got = json.loads(capsys.readouterr().out)
    assert got["counts"]["missing_output_rpc"] == got["counts"]["missing_graph"] == 1
    assert got["groups"]["cancelled"]["scheduled"] == 15
    assert "drain" not in got["groups"]


def test_observer_disabled_ignores_streams(tmp_path, capsys):
    base = _request_work_point(tmp_path)
    for engine, file in (("vllm", "events-0-1.jsonl"), ("tokenspeed", "control-0-1.jsonl")):
        args = [*base, "--engine", engine]
        assert batch_log.request_work_main(args) == 0
        expected = capsys.readouterr().out
        (tmp_path / file).write_text("not JSON")
        assert batch_log.request_work_main(args) == 0
        assert capsys.readouterr().out == expected


def test_observer_replay_and_equal_size_wrong_kind(tmp_path, capsys):
    import pytest
    streams = _observer_point(tmp_path)
    prompt = next(r for r in streams[0, "core"] if r["phase"] == "schedule")
    prompt["admitted"][0][2:] = [5, [6, 0, 2]]
    result = next(r for r in streams[0, "core"] if r["phase"] == "result")
    result["rows"][0][-1] = [6, 0, 2]
    log = tmp_path / "server.stdout.log"
    original = log.read_text()
    log.write_text(original.replace("ctx_reqs=1 ctx_tokens=3 gen_reqs=0 gen_tokens=0",
                                    "ctx_reqs=0 ctx_tokens=0 gen_reqs=1 gen_tokens=3"))
    with pytest.raises(SystemExit):
        _join_events(tmp_path, streams)
    assert "schedule differs from step" in capsys.readouterr().err
    log.write_text(original)
    assert _join_events(tmp_path, streams) == 0
    totals = json.loads(capsys.readouterr().out)["groups"]["drain"]
    assert totals["replay_budget"] == totals["scheduled_cached_prefix"] == 1
    assert totals["computed"] == 2 and totals["cache_read_mismatch"] == 1
