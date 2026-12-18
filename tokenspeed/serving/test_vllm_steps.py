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


class VllmStepsTest(unittest.TestCase):
    def setUp(self) -> None:
        with open(FIXTURE) as fh:
            self.steps, self.anchors, self.delayer = batch_log.parse_vllm_steps(fh)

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


if __name__ == "__main__":
    if sys.argv[1:] == ["--write-fixture"]:
        FIXTURE.write_text(build_fixture())
        sys.exit(0)
    unittest.main()
