"""serving/recipes/vllm-step-record/sitecustomize.py (RECIPE_STEP_RECORD=on): on stand-ins of the vLLM modules it
patches (vllm/v1/worker/iteration_timing.py, vllm/v1/core/sched/prefill_delayer.py and vllm/v1/engine/core.py of
the deepseek-v41-flash-8a13616 image's vLLM, and vllm/v1/core/sched/dp_prefill_hold.py of the nightly-124544149
image's, reduced to what the hook touches) and of torch, in a fresh Python whose PYTHONPATH starts with the hook
directory, as the recipe starts the engine. No GPU, no vLLM.

With RECIPE_TEST_VLLM_RUNTIME=<an unpacked image runtime> (serving/prepare_runtime.py --kind image) it also checks
that runtime's vLLM sources define every name and signature the hook patches (read with ast, nothing imported): the
iteration timing always, and the prefill delayer or the prefill hold, whichever that vLLM has.
"""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

HOOK = Path(__file__).resolve().parent / "recipes" / "vllm-step-record"

FAKE = {
    "torch/__init__.py": """\
        CLOCK = [100.0]  # the GPU clock, seconds; each recorded event takes the time and advances it 1 ms
        class Event:
            def __init__(self, enable_timing=False):
                self.t = None
            def record(self):
                self.t = CLOCK[0]
                CLOCK[0] += 0.001
            def query(self):
                return True
            def elapsed_time(self, end):
                return (end.t - self.t) * 1000.0
        class cuda:
            @staticmethod
            def synchronize():
                pass
        """,
    "vllm/__init__.py": "",
    "vllm/v1/__init__.py": "",
    "vllm/v1/worker/__init__.py": "",
    "vllm/v1/core/__init__.py": "",
    "vllm/v1/core/sched/__init__.py": "",
    "vllm/v1/engine/__init__.py": "",
    # the image's iteration_timing.py less its decorators and error handling
    "vllm/v1/worker/iteration_timing.py": """\
        from collections import deque
        from dataclasses import dataclass
        from itertools import count
        import torch

        @dataclass
        class IterationDetails:
            num_ctx_requests: int = 0
            num_ctx_tokens: int = 0
            num_generation_requests: int = 0
            num_generation_tokens: int = 0

        @dataclass
        class SchedulerIterationDetails:
            iteration_index: int
            num_ctx_requests: int
            num_ctx_tokens: int
            num_generation_requests: int
            num_generation_tokens: int
            elapsed_ms: float | None = None
            is_dummy: bool = False

        def _record_event():
            event = torch.Event(enable_timing=True)
            event.record()
            return event

        @dataclass
        class _TimedIteration:
            index: int
            details: IterationDetails
            is_dummy: bool
            start: torch.Event
            end: torch.Event

            def read(self):
                d = self.details
                return SchedulerIterationDetails(self.index, d.num_ctx_requests, d.num_ctx_tokens,
                                                 d.num_generation_requests, d.num_generation_tokens,
                                                 elapsed_ms=self.start.elapsed_time(self.end), is_dummy=self.is_dummy)

        class IterationTimer:
            def __init__(self):
                self._indices = count()
                self._started = None
                self._pending = deque()

            def start(self, details, is_dummy=False):
                self._started = None if details is None else (details, is_dummy, _record_event())

            def finish(self):
                if self._started is None:
                    return
                details, is_dummy, start = self._started
                self._started = None
                torch.CLOCK[0] += details.num_ctx_tokens / 1e5  # a prompt step takes longer
                index, end = next(self._indices), _record_event()
                self._pending.append(_TimedIteration(index, details, is_dummy, start, end))

            def take_ready(self):
                out = []
                while self._pending and self._pending[0].end.query():
                    out.append(self._pending.popleft().read())
                return out
        """,
    "vllm/v1/core/sched/prefill_delayer.py": """\
        from typing import NamedTuple

        class PrefillDelayerState(NamedTuple):
            prefillable: int
            blocked: int
            unreachable: int
            pending_tokens: int
            decodes: int
            kv_high: int
            partial: int
            queue_hot: int
            prefill_ran: int
            arrived: int

        class PrefillDelayer:
            def decide(self, state):
                if state.queue_hot and state.prefillable:
                    return True, "max_wait"
                if not state.prefillable:
                    return True, "no_prefill"
                return False, "hold_fill"
        """,
    # the nightly-124544149 image's dp_prefill_hold.py: the policy's state the hook reads, decisions scripted
    "vllm/v1/core/sched/dp_prefill_hold.py": """\
        class _Cost3D:
            f, a, b = 2.0, 1.5, 0.25

        class PrefillHoldPolicy:
            def __init__(self, log_stats, script):
                self.log_stats, self.script = log_stats, list(script)
                self.hold, self._held, self._t_dec, self._cost = False, None, 0.0345, _Cost3D()

            def update(self, rows):
                reason = self.script.pop(0)
                self.hold = reason in ("wait", "idle")
                if reason == "wait":
                    self._held = 0.0 if self._held is None else self._held + 0.001
                else:
                    self._held = None
                return reason
        """,
    "vllm/v1/engine/core.py": """\
        from vllm.v1.core.sched.prefill_delayer import PrefillDelayer

        class EngineCoreProc:
            pass

        class DPEngineCoreProc(EngineCoreProc):
            def __init__(self, dp_rank):
                self.prefill_delayer = PrefillDelayer()
                self.dp_rank = dp_rank
        """,
}

DRIVER = """\
import sys
import vllm.v1.worker.iteration_timing as it
import vllm.v1.engine.core as core
from vllm.v1.core.sched.prefill_delayer import PrefillDelayerState as S
timer = it.IterationTimer()
for ctx_reqs, ctx_tokens, gen_reqs, gen_tokens in ((0, 0, 100, 600), (3, 20000, 97, 582), (0, 0, 0, 0)):
    timer.start(it.IterationDetails(ctx_reqs, ctx_tokens, gen_reqs, gen_tokens), is_dummy=gen_reqs == 0)
    timer.finish()
    timer.take_ready()
engine = core.DPEngineCoreProc(dp_rank=5)
for prefillable, queue_hot in ((0, 0), (0, 0), (8, 0), (8, 0), (8, 1), (0, 0)):
    engine.prefill_delayer.decide(S(prefillable, 0, 0, 1000 * prefillable, 100, 0, 0, queue_hot, 0, 0))
print("driver done", flush=True)
"""


DRIVER_HOLD = """\
from vllm.v1.core.sched.dp_prefill_hold import PrefillHoldPolicy
script = ["no_decode", "no_decode", "wait", "wait", "wait", "cost", "no_decode"]
ranks = [PrefillHoldPolicy(log_stats=True, script=script), PrefillHoldPolicy(log_stats=False, script=script)]
rows = [(1.0, 0.03, 0.0, 1.0, 4000.0, 100.0, 3.0), (1.0, 0.03, 0.0, 0.0, 0.0, 90.0, 0.0)]
for _ in script:
    for policy in ranks:
        policy.update(rows)
print("driver done", flush=True)
"""


def write_tree(root: Path, files: dict[str, str]) -> None:
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(textwrap.dedent(text))


def load_hook():
    import importlib.util
    spec = importlib.util.spec_from_file_location("vllm_step_record_hook", HOOK / "sitecustomize.py")
    mod = importlib.util.module_from_spec(spec)
    env = os.environ.pop("VLLM_STEP_RECORD", None)
    try:
        spec.loader.exec_module(mod)
    finally:
        if env is not None:
            os.environ["VLLM_STEP_RECORD"] = env
    return mod


class StepRecordHookTest(unittest.TestCase):
    def run_driver(self, tmp: Path, switch: str | None, files: dict[str, str] = FAKE,
                   driver: str = DRIVER) -> subprocess.CompletedProcess:
        write_tree(tmp / "site", files)
        # the image's own sitecustomize, later on the path: the hook runs it too
        write_tree(tmp / "image", {"sitecustomize.py": "import os\nos.environ['IMAGE_SITECUSTOMIZE'] = 'ran'\n"})
        (tmp / "driver.py").write_text(driver + "import os\nprint('image', os.environ.get('IMAGE_SITECUSTOMIZE'))\n")
        env = {"PATH": os.environ["PATH"], "PYTHONPATH": f"{HOOK}:{tmp / 'site'}:{tmp / 'image'}"}
        if switch is not None:
            env["VLLM_STEP_RECORD"] = switch
        return subprocess.run([sys.executable, str(tmp / "driver.py")], env=env, text=True, capture_output=True)

    def test_on_prints_steps_and_delayer_changes(self) -> None:
        hook = load_hook()
        with tempfile.TemporaryDirectory() as name:
            done = self.run_driver(Path(name), "1")
        self.assertEqual(done.returncode, 0, done.stderr)
        lines = done.stdout.splitlines()
        self.assertIn("driver done", lines)
        self.assertIn("image ran", lines)
        anchors = [x for x in lines if x.startswith("vllm-step-anchor ")]
        steps = [x for x in lines if x.startswith("vllm-step ")]
        delayer = [x for x in lines if x.startswith("vllm-delayer ")]
        self.assertEqual(len(anchors), 1)
        self.assertRegex(anchors[0], r"^vllm-step-anchor dp=-1 wall=\d+\.\d{6} sync_us=\d+ pid=\d+$")
        self.assertEqual(len(steps), 3)
        fields = [dict(kv.split("=", 1) for kv in x.split()[1:]) for x in steps]
        self.assertEqual([f["i"] for f in fields], ["0", "1", "2"])
        self.assertEqual([f["ctx_tokens"] for f in fields], ["0", "20000", "0"])
        self.assertEqual([f["dummy"] for f in fields], ["0", "0", "1"])
        self.assertEqual([f["gen_tokens"] for f in fields], ["600", "582", "0"])
        # GPU times on the anchor's wall clock: each step 1 ms (+ 200 ms for the 20,000-token prompt), in order
        gpu = [float(f["gpu_ms"]) for f in fields]
        self.assertAlmostEqual(gpu[0], 1.0, places=3)
        self.assertAlmostEqual(gpu[1], 201.0, places=3)
        starts, ends = [float(f["start"]) for f in fields], [float(f["end"]) for f in fields]
        for s, e, g in zip(starts, ends, gpu):
            self.assertAlmostEqual(e - s, g / 1000.0, places=5)
        self.assertTrue(starts[0] < ends[0] <= starts[1] < ends[1] <= starts[2])
        # each line is the hook's own format string, so the reader's fixture built from it is the exact format
        f0 = {k: (float(v) if "." in v else int(v)) for k, v in fields[0].items()}
        self.assertEqual(hook.STEP_LINE.format(**f0), steps[0])
        # delayer: a line at each reason change and at each release (FIRE with prefillable ranks)
        got = [(dict(kv.split("=", 1) for kv in x.split()[1:])) for x in delayer]
        self.assertEqual([(g["dp"], g["step"], g["reason"], g["prev"], g["run"]) for g in got],
                         [("5", "1", "no_prefill", "None", "0"), ("5", "3", "hold_fill", "no_prefill", "2"),
                          ("5", "5", "max_wait", "hold_fill", "2"), ("5", "6", "no_prefill", "max_wait", "1")])

    def test_on_prints_prefill_hold_changes_from_rank_0(self) -> None:
        """vLLM main's cross-DP prefill hold (--enable-prefill-hold): a vllm-hold line at each change of the policy's
        reason, from the rank whose policy logs (DP rank 0) only, with the hold's length before the decision, the
        ranks' summed rows and the fitted step model."""
        hook = load_hook()
        with tempfile.TemporaryDirectory() as name:
            done = self.run_driver(Path(name), "1", driver=DRIVER_HOLD)
        self.assertEqual(done.returncode, 0, done.stderr)
        lines = [x for x in done.stdout.splitlines() if x.startswith("vllm-hold ")]
        got = [dict(kv.split("=", 1) for kv in x.split()[1:]) for x in lines]
        self.assertEqual([(g["dp"], g["step"], g["reason"], g["hold"], g["prev"], g["run"], g["held_s"]) for g in got],
                         [("0", "1", "no_decode", "0", "None", "0", "-1.000000"),
                          ("0", "3", "wait", "1", "no_decode", "2", "-1.000000"),
                          ("0", "6", "cost", "0", "wait", "3", "0.002000"),
                          ("0", "7", "no_decode", "0", "cost", "1", "-1.000000")])
        self.assertEqual({(g["work"], g["x"], g["x_max"], g["queued"], g["decodes"]) for g in got},
                         {("1", "4000", "4000", "3", "190")})
        self.assertEqual((got[0]["t_dec_ms"], got[0]["f_ms"], got[0]["a_ms_ktok"], got[0]["b_ms_ktok"]),
                         ("34.500", "2.000", "1.500", "0.250"))
        f0 = {k: (float(v) if "." in v else (None if v == "None" else (int(v) if v.lstrip("-").isdigit() else v)))
              for k, v in got[0].items()}
        self.assertEqual(hook.HOLD_LINE.format(**f0), lines[0])

    def test_off_patches_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            done = self.run_driver(Path(name), None)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(done.stdout.splitlines(), ["driver done", "image ran"])

    def test_refuses_a_vllm_without_iteration_timing(self) -> None:
        files = dict(FAKE)
        files["vllm/v1/worker/iteration_timing.py"] = "import torch\n"
        with tempfile.TemporaryDirectory() as name:
            done = self.run_driver(Path(name), "1", files)
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("VLLM_STEP_RECORD=1: vllm.v1.worker.iteration_timing has no IterationTimer", done.stderr)

    def test_anchor_chains_past_reanchor_ms(self) -> None:
        """An hour of 34.5 ms steps on a GPU clock read as float32 milliseconds (hipEventElapsedTime): with the
        anchor chained every REANCHOR_MS the steps' wall starts stay within 0.05 ms of the true ones (the printed
        microseconds included); from the first anchor alone the error grows past 0.1 ms (float32's step at 3.6e6 ms
        is 0.25 ms)."""
        import struct
        import types
        hook = load_hook()
        f32 = lambda x: struct.unpack("f", struct.pack("f", x))[0]  # noqa: E731

        class Event:
            clock = [0.0]

            def __init__(self, enable_timing=False):
                self.t = None

            def record(self):
                self.t = Event.clock[0]

            def elapsed_time(self, end):
                return f32((end.t - self.t) * 1000.0)

        torch = types.SimpleNamespace(Event=Event, cuda=types.SimpleNamespace(synchronize=lambda: None))

        class Details:
            num_ctx_requests = num_ctx_tokens = 0
            num_generation_requests, num_generation_tokens = 100, 600

        class Rec:
            def __init__(self, ms):
                self.iteration_index, self.elapsed_ms, self.is_dummy = 0, ms, False
                self.num_ctx_requests = self.num_ctx_tokens = 0
                self.num_generation_requests, self.num_generation_tokens = 100, 600

        class Timed:
            def __init__(self, start, end):
                self.start, self.end = start, end

            def read(self):
                return Rec(self.start.elapsed_time(self.end))

        class Timer:
            def start(self, details, is_dummy=False):
                pass

        def hour(reanchor_ms):
            mod = types.ModuleType("vllm.v1.worker.iteration_timing")
            mod.IterationTimer, mod._TimedIteration = type("T", (Timer,), {}), type("I", (Timed,), {})
            wall0 = 1_800_000_000.0
            lines = []
            hook.OUT.put = lines.append
            hook.REANCHOR_MS = reanchor_ms
            Event.clock[0] = 0.0
            hook.patch_iteration_timing(mod, torch=torch, wall=lambda: wall0 + Event.clock[0], dp_rank=lambda: 3)
            mod.IterationTimer().start(Details())  # the anchor at GPU time 0, wall0
            worst = 0.0
            for k in range(1, 3600 * 29):
                t = k * 0.0345123
                Event.clock[0] = t
                a = Event()
                a.record()
                Event.clock[0] = t + 0.034
                b = Event()
                b.record()
                mod._TimedIteration(a, b).read()
                got = float(lines[-1].split(" start=")[1].split()[0])
                worst = max(worst, abs(got - (wall0 + t)))
            self.assertTrue(lines[0].startswith("vllm-step-anchor dp=3 "))
            return worst

        self.assertLess(hour(30000.0), 5e-5)
        self.assertGreater(hour(float("inf")), 1e-4)

    def test_buffer_writes_whole_lines(self) -> None:
        hook = load_hook()
        r, w = os.pipe()
        now = [0.0]
        out = hook._Out(fd=w, clock=lambda: now[0])
        out.put("a")
        out.put("b")
        now[0] = 2.0
        out.put("c")  # FLUSH_S passed: one write of the three lines
        out.put("d")
        out.flush()
        os.close(w)
        self.assertEqual(os.read(r, 100), b"a\nb\nc\nd\n")
        os.close(r)

    @unittest.skipUnless(os.environ.get("RECIPE_TEST_VLLM_RUNTIME"), "set RECIPE_TEST_VLLM_RUNTIME to an image runtime")
    def test_runtime_has_what_the_hook_patches(self) -> None:
        root = Path(os.environ["RECIPE_TEST_VLLM_RUNTIME"])
        vllm = next(root.glob("rootfs/usr/local/lib/python3*/dist-packages/vllm"))

        def classes(rel):
            tree = ast.parse((vllm / rel).read_text())
            return {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}

        def methods(cls):
            return {n.name: [a.arg for a in n.args.args] for n in cls.body if isinstance(n, ast.FunctionDef)}

        it = classes("v1/worker/iteration_timing.py")
        self.assertEqual(methods(it["IterationTimer"])["start"], ["self", "details", "is_dummy"])
        self.assertIn("read", methods(it["_TimedIteration"]))
        fields = [n.target.id for n in it["_TimedIteration"].body if isinstance(n, ast.AnnAssign)]
        self.assertEqual(fields, ["index", "details", "is_dummy", "start", "end"])
        # the prefill delayer (the deepseek-v41-flash-8a13616 image) or the cross-DP prefill hold (vLLM main's)
        if (vllm / "v1/core/sched/prefill_delayer.py").exists():
            self.assertEqual(methods(classes("v1/core/sched/prefill_delayer.py")["PrefillDelayer"])["decide"],
                             ["self", "state"])
        else:
            hold = classes("v1/core/sched/dp_prefill_hold.py")
            self.assertEqual(methods(hold["PrefillHoldPolicy"])["update"], ["self", "rows"])
            init = (vllm / "v1/core/sched/dp_prefill_hold.py").read_text()
            for attr in ("self.hold = ", "self.log_stats = ", "self._held: float | None = None", "self._t_dec: ",
                         "self._cost = _Cost3D()", "self.f = ", "self.a = ", "self.b = "):
                self.assertIn(attr, init)
            fields = [n.target.id for n in hold["_RankRow"].body if isinstance(n, ast.AnnAssign)]
            self.assertEqual(fields, ["done", "period", "done_tokens", "work", "x", "decodes", "queued"])
        core = (vllm / "v1/engine/core.py").read_text()
        self.assertIn("class DPEngineCoreProc(EngineCoreProc):", core)
        self.assertRegex(core, r"self\.dp_rank = dp_rank")
        stats = (vllm / "v1/metrics/stats.py").read_text()
        for name in ("iteration_index", "num_ctx_requests", "num_ctx_tokens", "num_generation_requests",
                     "num_generation_tokens", "elapsed_ms", "is_dummy"):
            self.assertRegex(stats, rf"\n    {name}: ")


if __name__ == "__main__":
    unittest.main()
