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
import json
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

EVENT_FAKE = {
    **FAKE,
    "vllm/v1/engine/core.py": """\
        class EngineCore:
            def _wait_for_output(self, future):
                return future.result()
            def preprocess_add_request(self, request):
                return request, 0

        class EngineCoreProc(EngineCore):
            def _send_finish_outputs_to_client(self, req_ids, client_index, finish_reason, error=None):
                return req_ids

        class DPEngineCoreProc(EngineCoreProc):
            def __init__(self):
                self._init_data_parallel(None)
            def _init_data_parallel(self, vllm_config):
                self.dp_rank = 0
            def shutdown(self):
                return 42
        """,
    "vllm/v1/core/sched/scheduler.py": """\
        class Scheduler:
            def __init__(self):
                self.requests = {}
            def add_request(self, request):
                self.requests[request.request_id] = request
            def schedule(self, throttle_prefills=False):
                self._update_after_schedule(self.batch)
                return self.batch
            def _update_after_schedule(self, scheduler_output):
                for rid, n in scheduler_output.num_scheduled_tokens.items():
                    self.requests[rid].num_computed_tokens += n
            def finish_requests(self, request_ids, finished_status):
                return [self.requests.pop(r) for r in request_ids if r in self.requests]
            def update_from_output(self, scheduler_output, model_runner_output):
                out = model_runner_output
                for group in out.groups.values():
                    for item in group.outputs:
                        if item.finish_reason is not None:
                            del item.new_token_ids[2:]
                            self.requests.pop(item.request_id)
                return out.groups
        """,
    "vllm/v1/executor/__init__.py": "",
    "vllm/v1/executor/multiproc_executor.py": """\
        from vllm.v1.worker.gpu_worker import Worker
        class MessageQueue:
            def enqueue(self, obj, timeout=None):
                return obj
        class WorkerProc:
            def __init__(self, vllm_config):
                self.worker = Worker()
            def _execute_worker_rpc(self, rpc_request):
                call_id, method, args, kwargs, rank = rpc_request
                return getattr(self.worker, method)(*args, **kwargs)
            def enqueue_output(self, output, call_id=0):
                return output.get_output()
            def shutdown(self):
                pass
        """,
    "vllm/distributed/__init__.py": "",
    "vllm/distributed/parallel_state.py": """\
        class GroupCoordinator:
            def cpu_all_reduce_(self, tensor):
                return tensor
        """,
    "vllm/config/__init__.py": "",
    "vllm/config/parallel.py": """\
        class ParallelConfig:
            def sync_dp_state(self, dp_group, has_unfinished, pending_pause, scheduler_state=None):
                return has_unfinished, False, None
        """,
    "vllm/v1/worker/gpu/__init__.py": "",
    "vllm/v1/worker/gpu/async_utils.py": """\
        class StepTimingCollector:
            def forward_start(self):
                pass

        class AsyncOutput:
            def __init__(self, result):
                self.result = result
            def get_output(self):
                return self.result
        """,
    "vllm/v1/worker/gpu/model_runner.py": """\
        from types import SimpleNamespace as NS
        from vllm.distributed.parallel_state import GroupCoordinator

        def dispatch_cg_and_sync_dp(manager, num_reqs, num_tokens, *args):
            GroupCoordinator().cpu_all_reduce_(object())
            return NS(cg_mode=NS(name="FULL"), num_tokens=12, num_reqs=2), None
        """,
    "vllm/v1/worker/gpu_worker.py": """\
        from vllm.v1.worker.iteration_timing import IterationTimer, IterationDetails
        from vllm.v1.worker.gpu.model_runner import dispatch_cg_and_sync_dp
        from vllm.v1.worker.gpu.async_utils import StepTimingCollector

        class Worker:
            def __init__(self):
                self.iteration_timer = IterationTimer()
            def execute_model(self, scheduler_output):
                self.iteration_timer.start(scheduler_output.iteration_details)
                dispatch_cg_and_sync_dp(None, len(scheduler_output.num_scheduled_tokens),
                                        scheduler_output.total_num_scheduled_tokens)
                StepTimingCollector().forward_start()
            def sample_tokens(self, grammar_output):
                self.iteration_timer.finish()
            def execute_dummy_batch(self):
                self.iteration_timer.start(IterationDetails(), is_dummy=True)
                self.iteration_timer.finish()
                return self.iteration_timer.take_ready()
        """,
}

EVENT_SETUP = """\
from types import SimpleNamespace as NS
from vllm.v1.engine.core import DPEngineCoreProc
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.worker.gpu_worker import Worker
from vllm.v1.worker.gpu.async_utils import AsyncOutput
from vllm.v1.worker.iteration_timing import IterationDetails
from vllm.config.parallel import ParallelConfig

core, scheduler, worker = DPEngineCoreProc(), Scheduler(), Worker()

def add(rid, external, ctx, prompt):
    req = NS(request_id=rid, external_req_id=external, client_index=1, num_prompt_tokens=prompt,
             num_computed_tokens=ctx, is_prefill_chunk=False, num_output_placeholders=0,
             num_preemptions=0, replay_start=0, prompt_token_ids=["PRIVATE"],
             prefill_stats=NS(num_local_cached_tokens=ctx, num_external_cached_tokens=0,
                              num_computed_tokens=prompt-ctx))
    scheduler.add_request(core.preprocess_add_request(req)[0])

def run(counts, new, spec, details):
    batch = NS(num_scheduled_tokens=counts, scheduled_new_reqs=[NS(req_id=r) for r in new],
               scheduled_spec_decode_tokens=spec, total_num_scheduled_tokens=sum(counts.values()),
               iteration_details=details, preempted_req_ids=None)
    scheduler.batch = batch
    assert scheduler.schedule() is batch
    worker.execute_model(batch)
    worker.sample_tokens(None)
    return batch

"""

EVENT_FIRST = EVENT_SETUP + """
add("a", "first", 5, 8)
add("b", None, 0, 4)
first = run({"a": 3, "b": 2}, ["a", "b"], {}, IterationDetails(2, 5))
"""

EVENT_DRIVER = EVENT_FIRST + """
scheduler.requests["b"].is_prefill_chunk = True
scheduler.requests["a"].num_output_placeholders = 1
second = run({"a": 6, "b": 2}, [], {"a": ["PRIVATE"] * 5}, IterationDetails(1, 2, 1, 6))
reason = NS(name="FINISHED_ABORTED")
assert len(scheduler.finish_requests(iter(["b"]), reason)) == 1
assert core._send_finish_outputs_to_client(["b"], 1, NS(name="ABORT")) == ["b"]
add("b", "replacement", 0, 2)

def process(batch, n, stop, stats):
    tokens = ["PRIVATE"] * n
    item = NS(request_id="a", new_token_ids=tokens, finish_reason=stop, prefill_stats=stats)
    out = NS(req_ids=["b", "a"], sampled_token_ids=[[], tokens], groups={1: NS(outputs=[item])},
             num_drafted_tokens_per_req=[0, 5] if stop else None, num_verified_tokens_per_req=[0, 4] if stop else None)
    assert scheduler.update_from_output(batch, AsyncOutput(out).get_output()) is out.groups
    print("emitted", len(tokens))

process(first, 1, None, NS(num_local_cached_tokens=5, num_external_cached_tokens=0, num_computed_tokens=3))
process(second, 4, NS(name="LENGTH"), None)
print("read", [r.iteration_index for r in worker.execute_dummy_batch()])
assert ParallelConfig().sync_dp_state(None, False, False)[0] is False
scheduler.finish_requests(["b"], reason)
print("shutdown", core.shutdown())
"""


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
                   driver: str = DRIVER, events: bool = False, device: str | None = None,
                   prefix: str | None = None) -> subprocess.CompletedProcess:
        write_tree(tmp / "site", files)
        # the image's own sitecustomize, later on the path: the hook runs it too
        write_tree(tmp / "image", {"sitecustomize.py": "import os\nos.environ['IMAGE_SITECUSTOMIZE'] = 'ran'\n"})
        (tmp / "driver.py").write_text(driver + "import os\nprint('image', os.environ.get('IMAGE_SITECUSTOMIZE'))\n")
        env = {"PATH": os.environ["PATH"], "PYTHONPATH": f"{HOOK}:{tmp / 'site'}:{tmp / 'image'}"}
        if events:
            env["STEP_RECORD_EVENTS_DIR"] = str(tmp)
        if switch is not None:
            env["VLLM_STEP_RECORD"] = switch
        if device is not None:
            env["STEP_RECORD_DEVICE"] = device
        if prefix is not None:
            env["STEP_RECORD_PREFIX"] = prefix
        return subprocess.run([sys.executable, "-B", str(tmp / "driver.py")], env=env, text=True, capture_output=True)

    def test_event_stream_keeps_generations_and_delayed_indices(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            off = self.run_driver(root, None, EVENT_FAKE, EVENT_DRIVER, events=True)
            plain = self.run_driver(root, "1", EVENT_FAKE, EVENT_DRIVER)
            self.assertFalse(list(root.glob("events-*")))
            observed = self.run_driver(root, "1", EVENT_FAKE, EVENT_DRIVER, events=True)
            for run in (off, plain, observed):
                self.assertEqual(run.returncode, 0, run.stderr)
                self.assertEqual(run.stderr, "")
            path, = root.glob("events-*")
            data = path.read_text()
        self.assertNotIn("PRIVATE", data)
        self.assertEqual(off.stdout.splitlines(),
                         ["emitted 1", "emitted 2", "read [0, 1, 2]", "shutdown 42", "image ran"])
        normalize = lambda text: re.sub(r"(wall|sync_us|pid|start|end|read)=[0-9.]+", r"\1=*", text)  # noqa: E731
        self.assertEqual(normalize(plain.stdout), normalize(observed.stdout))
        stream = [json.loads(line) for line in data.splitlines()]
        self.assertEqual([r["seq"] for r in stream], list(range(1, len(stream) + 1)))
        self.assertEqual({(r["dp"], r["v"], r["dropped"]) for r in stream}, {(0, 1, 0)})
        self.assertEqual({r["pid"] for r in stream}, {int(path.stem.split("-")[-1])})
        self.assertTrue(all(r["wall_ns"] > 0 and r["mono_ns"] > 0 for r in stream))
        self.assertEqual((stream[0]["phase"], stream[-1]["phase"]), ("open", "close"))
        self.assertEqual(stream[-1]["pending"], [])
        self.assertEqual([stream[-1][k] for k in ("live", "batches", "ready", "intake", "missing_timers")], [0] * 5)

        def phase(name):
            return [r for r in stream if r["phase"] == name]

        a, b, replacement = phase("add")
        self.assertEqual([r["receive"] for r in phase("add")], [r["seq"] for r in phase("receive")])
        self.assertEqual([r["external"] for r in phase("receive")], ["first", None, "replacement"])
        self.assertEqual([r["rows"] for r in phase("finish")], [[[b["seq"], "b"]], [[replacement["seq"], "b"]]])
        self.assertEqual(phase("terminal")[0]["reason"], "ABORT")
        first, second = phase("schedule")
        self.assertEqual(first["admitted"], [[a["seq"], 0, 0, [5, 0, 3]], [b["seq"], 0, 0, [0, 0, 4]]])
        self.assertEqual(first["rows"], [[a["seq"], 5, 3, True, 0, 0], [b["seq"], 0, 2, True, 0, 0]])
        self.assertEqual(second["rows"], [[a["seq"], 8, 6, False, 5, 1], [b["seq"], 2, 2, True, 0, 0]])
        timers = phase("timer")
        self.assertEqual([r["b"] for r in timers], [first["seq"], second["seq"], phase("dispatch")[-1]["seq"]])
        self.assertEqual([r["i"] for r in timers], [0, 1, 2])
        self.assertEqual([r["dummy"] for r in timers], [False, False, True])
        self.assertEqual(timers[1]["graph"], ["FULL", 2, 8, 2, 12])
        lo, hi = timers[1]["reductions"][0]
        self.assertTrue(second["start_ns"] <= second["mono_ns"] <= timers[1]["execute_ns"][0] <= lo <= hi)
        self.assertTrue(hi <= timers[1]["forward_ns"] <= timers[1]["execute_ns"][1] <= timers[1]["sample_ns"])
        self.assertEqual([r["i"] for r in phase("device")], [0, 1, 2])
        self.assertGreater(phase("device")[0]["seq"], timers[2]["seq"])
        self.assertEqual(phase("consensus")[0]["b"], timers[2]["b"])
        one, two = phase("result")
        self.assertEqual([one["b"], two["b"]], [first["seq"], second["seq"]])
        self.assertLessEqual(one["get_ns"][1], one["update_ns"])
        self.assertEqual(one["rows"][0], [a["seq"], None, None, 1, 1, 1, None, [5, 0, 3]])
        self.assertEqual(two["rows"], [[a["seq"], 5, 4, 4, 2, 2, "LENGTH", None],
                                       [b["seq"], 0, 0, 0, 0, None, None, None]])

    def test_multiprocess_joins_wire_id_across_distinct_address_spaces(self) -> None:
        sender = EVENT_SETUP + """
from vllm.v1.executor.multiproc_executor import MessageQueue
queue = MessageQueue()
add("a", "first", 5, 8)
scheduler.batch = NS(num_scheduled_tokens={"a": 3}, scheduled_new_reqs=[NS(req_id="a")],
                     scheduled_spec_decode_tokens={}, preempted_req_ids=None)
batch = scheduler.schedule()
for rpc, method, args in [(71, "execute_model", (batch,)), (75, "sample_tokens", (None,))]:
    msg = (rpc, method, args, {}, 0)
    assert queue.enqueue(msg) is msg
    print(rpc, method)
tokens = [12345678]
item = NS(request_id="a", new_token_ids=tokens, finish_reason=NS(name="STOP"), prefill_stats=None)
out = NS(req_ids=["a"], sampled_token_ids=[tokens], num_drafted_tokens_per_req=None,
         num_verified_tokens_per_req=None, groups={0: NS(outputs=[item])})
assert scheduler.update_from_output(batch, core._wait_for_output(NS(result=lambda: out))) is out.groups
core.shutdown()
"""
        receiver = """
from types import SimpleNamespace as NS
from vllm.v1.executor.multiproc_executor import WorkerProc
from vllm.v1.worker.iteration_timing import IterationDetails
from vllm.v1.worker.gpu.async_utils import AsyncOutput
proc = WorkerProc(vllm_config=NS(parallel_config=NS(data_parallel_rank=0)))
batch = NS(iteration_details=IterationDetails(1, 3), num_scheduled_tokens={"a": 3}, total_num_scheduled_tokens=3)
for rpc, method in MESSAGES:
    args = (batch,) if method == "execute_model" else (None,)
    proc._execute_worker_rpc((rpc, method, args, {}, 0))
proc._execute_worker_rpc((81, "execute_dummy_batch", (), {}, 0))
assert proc.enqueue_output(AsyncOutput(42), call_id=75) == 42
proc.shutdown()
"""
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            sent = self.run_driver(root, "1", EVENT_FAKE, sender, events=True)
            self.assertEqual(sent.returncode, 0, sent.stderr)
            messages = [(int(i), method) for i, method in re.findall(r"^(\d+) (\w+)$", sent.stdout, re.M)]
            self.assertEqual(messages, [(71, "execute_model"), (75, "sample_tokens")])
            got = self.run_driver(root, "1", EVENT_FAKE, f"MESSAGES = {messages!r}\n" + receiver, events=True)
            self.assertEqual(got.returncode, 0, got.stderr)
            streams = [[json.loads(line) for line in path.read_text().splitlines()] for path in root.glob("events-*")]
        self.assertEqual(len(streams), 2)
        self.assertEqual({stream[0]["role"] for stream in streams}, {"core", "worker"})
        for stream in streams:
            self.assertEqual((stream[-1]["phase"], stream[-1]["dropped"]), ("close", 0))
        phases = {}
        for stream in streams:
            for row in stream:
                phases.setdefault(row["phase"], []).append(row)
        schedule, = phases["schedule"]
        result, = phases["result"]
        self.assertEqual([r["b"] for r in phases["send"]], [schedule["seq"], schedule["seq"]])
        self.assertEqual(result["b"], schedule["seq"])
        self.assertIsNotNone(result["get_ns"])
        self.assertEqual(result["rows"][0][5:7], [1, "STOP"])
        real, dummy = phases["timer"]
        self.assertNotEqual(real["pid"], schedule["pid"])
        self.assertEqual((real["rpc"], real["sample_rpc"], real["i"]), (71, 75, 0))
        self.assertEqual((dummy["rpc"], dummy["i"]), (81, 1))
        self.assertEqual(phases["output"][0]["rpc"], 75)
        self.assertEqual([r["i"] for r in phases["device"]], [0, 1])

    def test_incomplete_result_and_unread_timer_are_visible(self) -> None:
        driver = EVENT_FIRST + """
bad = NS(req_ids=["a"], sampled_token_ids=[[1]], num_drafted_tokens_per_req=[], num_verified_tokens_per_req=[],
         groups={})
assert scheduler.update_from_output(first, bad) is bad.groups
core.shutdown()
"""
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            run = self.run_driver(root, "1", EVENT_FAKE, driver, events=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertIn("step observer lost data: IndexError", run.stderr)
            rows = [json.loads(line) for line in next(root.glob("events-*")).read_text().splitlines()]
        self.assertEqual(rows[-1]["pending"], [0])
        self.assertEqual(rows[-1]["dropped"], 1)
        self.assertNotIn("result", [r["phase"] for r in rows])

    def test_failed_timer_does_not_shift_the_next_join(self) -> None:
        files = dict(EVENT_FAKE)
        timing = "vllm/v1/worker/iteration_timing.py"
        files[timing] = files[timing].replace("self._pending.append(", "if index != 0: self._pending.append(")
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            run = self.run_driver(root, "1", files, EVENT_DRIVER, events=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            rows = [json.loads(line) for line in next(root.glob("events-*")).read_text().splitlines()]
        self.assertEqual([r["i"] for r in rows if r["phase"] == "timer"], [None, 1, 2])
        self.assertEqual([r["i"] for r in rows if r["phase"] == "device"], [1, 2])
        self.assertEqual(rows[-1]["missing_timers"], 1)
        self.assertEqual(rows[-1]["pending"], [])

    def test_expert_window_belongs_to_snapshot_not_later_policy_call(self) -> None:
        from types import SimpleNamespace as NS
        hook = load_hook()
        cpu = NS(device=NS(type="cpu"), numpy=lambda: NS(dtype=NS(str="|u1"), shape=(1, 2),
                                                        tobytes=lambda: bytes((1, 2))))
        gpu = NS(device=NS(type="cuda"), numpy=lambda: self.fail("attempted a device read"))
        stats = NS(global_expert_load_window=cpu, prefill_expert_load_window=gpu)
        with tempfile.TemporaryDirectory() as name:
            events = hook._Events(name, 0)
            events.active = {"b": 7}
            events.window(10, None, stats, gpu, (), gpu)
            events.active = {"b": 8}
            events.experts(20, None, cpu, None, stats, gpu)
            events.close()
            rows = [json.loads(line) for line in next(Path(name).glob("events-*")).read_text().splitlines()]
        self.assertEqual(rows[1]["b"], 7)
        self.assertEqual(rows[1]["total"], ["|u1", [1, 2], "AQI="])
        self.assertIsNone(rows[1]["prefill"])
        self.assertIsNone(rows[1]["old"])
        self.assertEqual(rows[-1]["windows"], 0)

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

    def test_prefix_requires_explicit_opt_in(self):
        files = {k: textwrap.dedent(v) for k, v in EVENT_FAKE.items()}
        files["vllm/v1/engine/core.py"] += """
EngineCoreProc._report_idle = lambda self, idle: None
EngineCoreProc._handle_shutdown = lambda self: False
DPEngineCoreProc._handle_client_request = lambda *a: None
"""
        driver = """from vllm.v1.engine.core import EngineCore
print("attached", EngineCore.__init__ is not object.__init__)
"""
        rev = "a" * 40
        for switch, revision, prefix, expected in (
            (None, rev, "1", False), ("1", None, "1", False), ("1", rev, None, False),
            ("1", rev, "0", False), ("1", rev, "1", True),
        ):
            with tempfile.TemporaryDirectory() as tmp:
                proc = self.run_driver(Path(tmp), switch, files, driver, True, revision, prefix)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertEqual(proc.stderr, "")
                self.assertIn(f"attached {expected}", proc.stdout)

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

        if not (vllm / "v1/core/sched/dp_prefill_hold.py").exists():
            return
        self.assertLess(core.index("self._init_data_parallel(vllm_config)"),
                        core.index("super().__init__(", core.index("class EngineCoreProc(")))
        self.assertLess(core.index("super().__init__(", core.index("class EngineCoreProc(")),
                        core.index("input_thread.start()"))
        signatures = {
            "v1/core/kv_cache_coordinator.py": {
                "KVCacheCoordinator.get_num_blocks_to_allocate": "self request_id num_tokens new_computed_blocks "
                    "num_encoder_tokens total_computed_tokens num_local_computed_tokens num_tokens_main_model "
                    "apply_admission_cap prefill_end num_prompt_tokens reachable_boundaries",
                "KVCacheCoordinator.cache_blocks": "self request num_computed_tokens",
                "KVCacheCoordinator.evict_uncomputed_blocks": "self request_id num_computed_tokens",
                "KVCacheCoordinator.has_unmaterialized_hit": "self new_computed_blocks num_local_computed_tokens",
                "HybridKVCacheCoordinator.find_longest_cache_hit":
                    "self block_hashes max_cache_hit_length num_request_tokens"},
            "v1/core/single_type_kv_cache_manager.py": {
                "SingleTypeKVCacheManager._apply_cow": "self request_id block_idx source_block cow_block",
                "SingleTypeKVCacheManager.pop_blocks_for_free": "self request_id",
                "FullAttentionManager.find_longest_cache_hit": "cls block_hashes max_length kv_cache_group_ids "
                    "block_pool block_size manager_config alignment_tokens dcp_world_size num_request_tokens"},
            "v1/core/kv_cache_manager.py": {
                "KVCacheManager.allocate_slots": "self request num_new_tokens num_new_computed_tokens "
                    "new_computed_blocks num_lookahead_tokens num_external_computed_tokens delay_cache_blocks "
                    "num_encoder_tokens full_sequence_must_fit reserved_blocks has_scheduled_reqs skip_zeroing_group_ids"},
            "v1/engine/core.py": {
                "DPEngineCoreProc._init_data_parallel": "self vllm_config", "DPEngineCoreProc.shutdown": "self",
                "EngineCore._wait_for_output": "self future",
                "EngineCore.preprocess_add_request": "self request",
                "EngineCoreProc._send_finish_outputs_to_client": "self req_ids client_index finish_reason error"},
            "v1/executor/multiproc_executor.py": {
                "WorkerProc.__init__": "self vllm_config local_rank rank distributed_init_method input_shm_handle "
                                       "shared_worker_lock is_driver_worker",
                "WorkerProc.shutdown": "self", "WorkerProc._execute_worker_rpc": "self rpc_request",
                "WorkerProc.enqueue_output": "self output call_id"},
            "distributed/device_communicators/shm_broadcast.py": {"MessageQueue.enqueue": "self obj timeout"},
            "v1/core/sched/scheduler.py": {
                "Scheduler.add_request": "self request", "Scheduler.schedule": "self throttle_prefills",
                "Scheduler._free_request_blocks": "self request",
                "Scheduler._preempt_request": "self request timestamp drop_stale_output",
                "Scheduler._mark_prefix_replay": "self request num_hit_tokens window_loaded",
                "Scheduler.finish_requests": "self request_ids finished_status",
                "Scheduler._update_after_schedule": "self scheduler_output",
                "Scheduler.update_from_output": "self scheduler_output model_runner_output"},
            "v1/worker/gpu_worker.py": {
                "Worker.execute_model": "self scheduler_output", "Worker.sample_tokens": "self grammar_output",
                "Worker.execute_dummy_batch": "self"},
            "v1/worker/iteration_timing.py": {"IterationTimer.finish": "self", "_TimedIteration.read": "self"},
            "v1/worker/gpu/async_utils.py": {
                "AsyncOutput.get_output": "self", "StepTimingCollector.forward_start": "self"},
            "distributed/parallel_state.py": {"GroupCoordinator.cpu_all_reduce_": "self tensor"},
            "config/parallel.py": {
                "ParallelConfig.sync_dp_state": "self dp_group has_unfinished pending_pause scheduler_state"},
            "distributed/eplb/policy/lpt_2d.py": {
                "Lpt2dEplbPolicy.rebalance_experts": "self stats old_global_expert_indices"},
            "distributed/eplb/policy_process.py": {
                "EplbPolicyProcess.rebalance_experts": "self stats old_global_expert_indices"},
            "distributed/eplb/eplb_state.py": {"_planning_stats": "window topology prefill"},
            "v1/worker/gpu/dp_utils.py": {
                "dispatch_cg_and_sync_dp": "cudagraph_manager num_reqs num_tokens uniform_token_count dp_size dp_rank "
                                           "max_query_len need_eager num_active_loras parallel_config allow_ubatching "
                                           "uniform_decode allow_skip_drafts dp_sync_state"},
        }
        for rel, expected in signatures.items():
            tree = ast.parse((vllm / rel).read_text())
            found = {n.name: [a.arg for a in n.args.args] for n in tree.body if isinstance(n, ast.FunctionDef)}
            for cls in (n for n in tree.body if isinstance(n, ast.ClassDef)):
                found.update({f"{cls.name}.{k}": v for k, v in methods(cls).items()})
            for name, params in expected.items():
                self.assertEqual(found[name], params.split(), (rel, name))

        for rel, snippets in {
            "v1/request.py": ["self.num_preemptions = 0", "self.replay_start = 0", "self.prefill_stats:"],
            "v1/metrics/stats.py": ["num_local_cached_tokens: int", "num_external_cached_tokens: int",
                                    "num_computed_tokens: int"],
            "v1/engine/__init__.py": ["external_req_id: str | None", "new_token_ids: list[int]"],
            "v1/engine/core.py": ["future, scheduler_output, exec_model_fut = batch_queue.pop()",
                                  "self._process_aborts_queue()", "self._init_data_parallel(vllm_config)",
                                  "frontend_hashes = frontend_block_hashes(request, self.prefix_hash_config)"],
            "config/parallel.py": ["self.world_size_across_dp > 1", 'backend: DistributedExecutorBackend = "mp"'],
            "v1/executor/multiproc_executor.py": [
                "self.rpc_broadcast_mq.enqueue((call_id, send_method, args, kwargs, output_rank))",
                "call_id, method, args, kwargs, output_rank = rpc_request",
                "self.enqueue_output(output, call_id)", "output = output.get_output()"],
            "v1/executor/uniproc_executor.py": ["args=(scheduler_output,)", "run_method(self.driver_worker"],
            "v1/core/sched/async_scheduler.py": ["super()._update_after_schedule(scheduler_output)"],
            "v1/core/sched/scheduler.py": ["self._update_after_schedule(scheduler_output)",
                                           "del new_token_ids[num_new:]", "enumerate(model_runner_output.req_ids)"],
            "v1/worker/iteration_timing.py": ["self._pending.append(_TimedIteration(index,", "self._pending[0].read()"],
            "v1/worker/gpu/model_runner.py": [
                "from vllm.v1.worker.gpu.dp_utils import DPSyncState, dispatch_cg_and_sync_dp",
                "self.step_timing.forward_start()", "batch_desc.cg_mode"],
            "v1/worker/gpu/async_utils.py": ["self.model_runner_output.sampled_token_ids = sampled_token_ids",
                                              "num_drafted_tokens_per_req = num_drafted",
                                              "num_verified_tokens_per_req = num_verified"],
            "v1/worker/gpu/dp_utils.py": ["get_dp_group().cpu_all_reduce_(tensor)"],
            "distributed/eplb/async_worker.py": ["eplb_stats.global_expert_load_window.cpu()",
                                                  "policy.rebalance_experts("],
        }.items():
            source = (vllm / rel).read_text()
            for snippet in snippets:
                self.assertIn(snippet, source, (rel, snippet))


if __name__ == "__main__":
    unittest.main()
