"""CPU checks for the optional vLLM step sidecars, including the pinned shutdown code when available."""

import ast
import importlib.util
import json
import os
import textwrap
from collections import Counter
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

import test_vllm_step_record as base

spec = importlib.util.spec_from_file_location("step_device", base.HOOK / "step_device.py")
device = importlib.util.module_from_spec(spec)
spec.loader.exec_module(device)
REV = "a" * 40
MP = "vllm/v1/executor/multiproc_executor.py"
CORE = "vllm/v1/engine/core.py"
SCHED = "vllm/v1/core/sched/scheduler.py"
GPU = "vllm/v1/worker/gpu/"
CONFIG = """
from types import SimpleNamespace as NS
pc = NS(data_parallel_rank=3, tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=8)
cfg = NS(parallel_config=pc)
"""
WORKER = CONFIG + """
from vllm.v1.executor.multiproc_executor import WorkerProc
from vllm.v1.worker.iteration_timing import IterationDetails
from vllm.v1.worker.gpu.async_utils import AsyncOutput
import torch
proc = WorkerProc(cfg)
def rpc(i, method, *args):
    proc._execute_worker_rpc((i, method, args, {}, 0))
batch = NS(iteration_details=IterationDetails(1, 29822), num_scheduled_tokens={"PRIVATE": 29822},
           total_num_scheduled_tokens=29822)
"""
SERVE = """
rpc(71, "execute_model", batch)
rpc(75, "sample_tokens", None)
rpc(81, "execute_dummy_batch")
assert proc.enqueue_output(AsyncOutput(42), 75) == 42
print("served", torch.syncs)
proc.shutdown()
"""


def files():
    f = {k: textwrap.dedent(v) for k, v in base.EVENT_FAKE.items()}
    f["torch/__init__.py"] += """
from types import SimpleNamespace as NS
syncs = 0
def sync():
    global syncs
    syncs += 1
cuda.synchronize = sync
cuda.current_stream = lambda: NS(stream_id=11, cuda_stream=1234)
cuda.is_current_stream_capturing = lambda: False
class Marker(Event):
    def record(self, stream):
        assert self.t is None
        self.stream = stream
        super().record()
cuda.Event = Marker
"""
    f[MP] += """
    def handle_output(self, output, call_id=0):
        pass
"""
    f[GPU + "async_utils.py"] = f[GPU + "async_utils.py"].replace(
        "    def forward_start", "    def record_batch(self, input_batch, full_cudagraph): pass\n    def forward_start"
    ).replace("self.result = result", """self.result = result
        self.copy_stream = type('Stream', (), dict(stream_id=22))()
    def wait_for_stream(self, main_stream): pass""")
    f[GPU + "model_runner.py"] = f[GPU + "model_runner.py"].replace(
        "num_tokens=12, num_reqs=2", """num_tokens=576, num_reqs=96, uniform_token_count=6,
              max_query_len=6, num_ubatches=1""").replace(
        "cpu_all_reduce_(object())", """cpu_all_reduce_(NS(device=NS(type="cpu"), shape=(7,8),
        tolist=lambda: [[num_tokens]*8] + [[0]*8]*6))""")
    f[GPU + "model_runner.py"] += """
from vllm.v1.worker.gpu.async_utils import StepTimingCollector
class GPUModelRunner:
    def _dummy_run(self): pass
    def execute_model(self): pass
    def prepare_inputs(self): pass
    def prepare_attn(self): pass
    def prepare_dummy_attn(self): pass
    def sample(self): pass
    def sample_tokens(self): pass
    def postprocess_sampled(self): pass
"""
    f[CORE] = f[CORE].replace("self._init_data_parallel(None)", """import queue
        self.input_queue = queue.Queue()
        self._init_data_parallel(self.cfg)""") + """
    def _handle_client_request(self, request_type, request):
        self.scheduler.add_request(request[0])
def idle(self, idle): self._reported_idle = idle
EngineCoreProc._reported_idle = False
EngineCoreProc._report_idle = idle
EngineCoreProc._handle_shutdown = lambda self: False
"""
    f[SCHED] += """
    prefill_hold = None
    def _effective_long_prefill_threshold(self, num_eligible_reqs):
        return 8192
    def _clip_prefill_chunk_end(self, request, num_computed_tokens, num_new_tokens):
        return num_new_tokens - 2
    def _get_local_prefix_cache_hit(self, request, max_cache_hit_length=None):
        return "PRIVATE", 5, 4, False
    def _handle_blocked_waiting_request(self, request):
        return True
"""
    return f


def run(root, driver, fixture=None, revision=REV):
    proc = base.StepRecordHookTest().run_driver(root, "1", fixture or files(), driver, events=True, device=revision)
    assert proc.returncode == 0, proc.stderr
    return proc


def read(root):
    path, = (root / "device").glob("*.jsonl")
    data = path.read_text()
    assert "PRIVATE" not in data and data.endswith("\n")
    rows = [json.loads(line) for line in data.splitlines()]
    assert rows[0]["event"] == "open" and rows[-1]["event"] == "close"
    assert rows[0]["revision"] == REV and rows[0]["peers"] == 8
    for i, row in enumerate(rows, 1):
        assert row["seq"] == i and row["rank"] == 3 and row["pid"] == rows[0]["pid"]
        lo, wall, raw, hi = row["anchor"]
        assert 0 < lo <= hi and raw > 0 and wall > 0
    return rows


def primary(root):
    path, = root.glob("events-*.jsonl")
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_opt_in_and_async_anchor(tmp_path):
    for name, revision, syncs in (("legacy", None, 2), ("bad", "a" * 39, 2), ("device", REV, 0)):
        root = tmp_path / name
        proc = run(root, WORKER + SERVE, revision=revision)
        assert f"served {syncs}" in proc.stdout
        assert ("refused" in proc.stderr) == (name == "bad")
        assert (root / "device").exists() == (name == "device")
        assert [r["i"] for r in primary(root) if r["phase"] == "device"] == [0, 1]
    assert not proc.stderr
    rows = read(root)
    clock, = [r for r in rows if r["event"] == "clock"]
    assert clock["before"][3] <= clock["after"][0]
    submit, dummy = [r for r in rows if r["event"] == "submit"]
    assert (submit["rpc"], submit["sample_rpc"], submit["i"], submit["dummy"]) == (71, 75, 0, False)
    assert submit["votes"][0][0] == [29822] * 8
    assert dummy["i"] == 1 and dummy["dummy"] and dummy["rpc"] == 81
    assert [r["rpc"] for r in rows if r["event"] == "get"] == [75]
    real, next_step = [r["ranges"][0] for r in rows if r["event"] == "result"]
    assert "gap_ms" not in real and next_step["gap_ms"] > 0
    assert next_step["previous_dispatch"] == submit["dispatch"]
    assert rows[-1]["results"] == rows[-1]["submitted"] == 2
    assert rows[-1]["dropped"] == primary(root)[-1]["dropped"] == 0


def test_unknown_index_is_not_renumbered(tmp_path):
    f = files()
    timer = "vllm/v1/worker/iteration_timing.py"
    f[timer] = f[timer].replace("self._pending.append(", "if index != 0: self._pending.append(")
    run(tmp_path, WORKER + SERVE, f)
    rows = read(tmp_path)
    assert [(r["i"], r["error"]) for r in rows if r["event"] == "result"] == [
        (None, "missing_index"), (1, None)]
    assert rows[-1]["dropped"] == 1


def test_startup_and_unread_tail(tmp_path):
    run(tmp_path, WORKER + """
def compile():
    proc.worker.execute_model(NS(iteration_details=None, num_scheduled_tokens={"a": 2}, total_num_scheduled_tokens=2))
    proc.worker.sample_tokens(None)
    proc.worker.execute_model(NS(iteration_details=None, num_scheduled_tokens={}, total_num_scheduled_tokens=0))
proc.worker.compile = compile
rpc(7, "compile")
rpc(71, "execute_model", batch)
rpc(75, "sample_tokens", None)
proc.shutdown()
""")
    rows = read(tmp_path)
    init, empty, real = [r for r in rows if r["event"] == "submit"]
    assert init["rpc"] == empty["rpc"] == 7 and init["dispatch"] != empty["dispatch"]
    assert init["i"] is empty["i"] is None and empty["empty"] and not init["empty"]
    assert real["i"] == 0 and rows[-1]["unread"] == primary(tmp_path)[-1]["pending"] == [0]
    assert rows[-1]["results"] == 3 and rows[-1]["dropped"] == 0


def test_inflight_is_not_closed_as_complete(tmp_path):
    run(tmp_path, WORKER + 'rpc(71, "execute_model", batch)\nproc.shutdown()\n')
    close = read(tmp_path)[-1]
    assert close["interrupted"]["rpc"] == 71 and close["dropped"] == 1 and close["results"] == 0


@pytest.mark.parametrize("failure", ["pending_at_close", "marker_query", "invalid_time", "range_limit", "pending_limit"])
def test_loss(tmp_path, failure):
    change = {
        "pending_at_close": "torch.cuda.Event.query = lambda self: False",
        "marker_query": "torch.cuda.Event.query = lambda self: 1 / 0",
        "invalid_time": "torch.cuda.Event.elapsed_time = lambda *args: float('nan')",
        "range_limit": "import step_device; step_device.MAX_RANGES = 0",
        "pending_limit": "import step_device; step_device.MAX_PENDING = 0",
    }[failure]
    run(tmp_path, WORKER + change + SERVE)
    rows = read(tmp_path)
    result, dummy = [r for r in rows if r["event"] == "result"]
    assert result["error"] == failure and rows[-1]["dropped"] == 2
    assert dummy["error"] == ("invalid_gap" if failure == "invalid_time" else failure)
    if failure == "pending_at_close":
        assert result["observed_ns"] is None and result["last_pending_ns"] is not None


def test_query_bounds_and_copy_stream(tmp_path):
    f = files()
    key = GPU + "async_utils.py"
    f[key] = f[key].replace("def __init__(self, result):",
                            "def __init__(self, result, main_stream=None, copy_stream=None):")
    run(tmp_path, WORKER + """
torch.cuda.Event.query = lambda self: False
rpc(71, "execute_model", batch)
output = AsyncOutput("PRIVATE", main_stream=torch.cuda.current_stream(), copy_stream=NS(stream_id=22))
output.wait_for_stream(torch.cuda.current_stream())
rpc(75, "sample_tokens", None)
torch.cuda.Event.query = lambda self: True
proc.shutdown()
""", f)
    rows = read(tmp_path)
    result, = [r for r in rows if r["event"] == "result"]
    assert result["last_pending_ns"] < result["observed_ns"]
    outer, copy, join = result["ranges"]
    assert copy["stream"] == join["stream"] == 22 and copy["waits_for"] == join["waits_for"] == outer["stream"] == 11
    assert outer["handle"] == 1234 and copy["handle"] is None
    assert outer["offset_ms"] == copy["offset_ms"] == 0 and join["offset_ms"] > 0
    assert copy["record_start_ns"][1] <= copy["begin_ns"] <= copy["return_ns"] <= copy["record_end_ns"][0]


def test_graph_capture_reuse_and_real_sizes(tmp_path):
    f = files()
    runner = GPU + "model_runner.py"
    f[runner] = f[runner].replace("num_tokens=576, num_reqs=96", "num_tokens=num_tokens, num_reqs=num_tokens//6")
    f[GPU + "cudagraph_utils.py"] = """
class Graph:
    pass
class CudaGraphManager:
    def __init__(self):
        self.graphs = {}
    def capture(self, create_forward_fn):
        for desc in self.descs:
            forward = create_forward_fn(desc)
            forward(type("Mode", (), {"name":"NONE"}))
            forward(desc.cg_mode)
            self.graphs[desc] = Graph()
    def run_fullgraph(self, desc):
        return self.graphs[desc]
    def run_pw_graph(self): pass
"""
    run(tmp_path, WORKER + """
import sitecustomize
from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager
class Desc:
    cg_mode = NS(name="FULL")
    uniform_token_count = max_query_len = 6
    num_ubatches = 1
    def __init__(self, n):
        self.num_reqs, self.num_tokens = n, 6*n
mgr = CudaGraphManager()
mgr.descs = [Desc(96), Desc(120)]
rec = sitecustomize.EVENTS.recorder
def factory(desc):
    def forward(mode):
        if mode.name == "FULL":
            rec.start("qkv", rows=desc.num_tokens)
    return forward
before = torch.CLOCK[0]
mgr.capture(factory)
assert before == torch.CLOCK[0]
for i, n in enumerate((576, 576, 720)):
    batch.total_num_scheduled_tokens = n
    batch.num_scheduled_tokens = {str(j):6 for j in range(n//6)}
    rpc(11+2*i, "execute_model", batch)
    desc = mgr.descs[i//2]
    assert mgr.run_fullgraph(desc) is mgr.graphs[desc]
    rpc(12+2*i, "sample_tokens", None)
proc.shutdown()
""", f)
    rows = read(tmp_path)
    assert [r["operations"][0]["rows"] for r in rows if r["event"] == "capture"] == [576, 720]
    assert [r["descriptors"][0][2] for r in rows if r["event"] == "submit"] == [576, 576, 720]
    replay = [r["ranges"][1] for r in rows if r["event"] == "result"]
    assert [r["graph"] for r in replay] == [1, 1, 2]
    assert replay[0]["record_start_ns"] != replay[1]["record_start_ns"]
    assert all(r["duration_ms"] > 0 for r in replay)
    assert rows[-1]["dropped"] == 0


def test_eager_sizes_and_runner_permutation(tmp_path):
    f = files()
    key = GPU + "model_runner.py"
    f[key] = f[key].replace("num_tokens=576, num_reqs=96", "num_tokens=num_tokens, num_reqs=num_reqs").replace(
        'name="FULL"', 'name="NONE"').replace("def prepare_inputs(self): pass",
                                            "def prepare_inputs(self, scheduler_output): return self.batch")
    run(tmp_path, WORKER + """
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
runner = GPUModelRunner()
def arr(*xs):
    return NS(tolist=lambda: list(xs))
for i, n in enumerate((29822, 29824, 32767, 32768)):
    batch.num_scheduled_tokens = {"PRIVATE": n-6, "b": 6}
    batch.total_num_scheduled_tokens = n
    rpc(1+2*i, "execute_model", batch)
    runner.batch = NS(req_ids=["b", "PRIVATE"], num_scheduled_tokens=arr(6, n-6), num_computed_tokens_np=arr(32, 7),
                      num_computed_prefill_tokens_np=arr(10, 7), prefill_len_np=arr(10, n+1),
                      query_start_loc_np=arr(0, 6, n), cu_num_logits_np=arr(0, 6, 7), idx_mapping_np=arr(37, 0),
                      num_draft_tokens_per_req=arr(5, 0), prefill_runs_as_decode_np=arr(False, False))
    assert runner.prepare_inputs(batch) is runner.batch
    rpc(2+2*i, "sample_tokens", None)
proc.shutdown()
""", f)
    rows = read(tmp_path)
    steps = [r for r in rows if r["event"] == "submit"]
    assert [r["descriptors"][0][2] for r in steps] == [29822, 29824, 32767, 32768]
    for r in steps:
        assert r["descriptors"][0][3][0] == "NONE"
        assert r["inputs"]["order"] == [1, 0] and r["inputs"]["computed"] == [32, 7]
        assert r["inputs"]["slots"] == [37, 0] and r["inputs"]["drafts"] == [5, 0]
        assert r["inputs"]["scheduled"][1] + 6 == r["inputs"]["offsets"][-1] == r["descriptors"][0][2]
    assert rows[-1]["dropped"] == 0


def test_breakable_capture_replay_and_unknown_graph(tmp_path):
    f = files()
    f["vllm/compilation/__init__.py"] = ""
    f["vllm/compilation/breakable_cudagraph.py"] = """
class BreakableCUDAGraphCapture:
    num_graphs, num_eager_breaks = 3, 2
    def replay(self):
        return 42
class BreakableCUDAGraphWrapper:
    def _capture(self, entry, args, kwargs):
        entry.capture = BreakableCUDAGraphCapture()
        return args[0]()
"""
    run(tmp_path, WORKER + """
import sitecustomize
from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture, BreakableCUDAGraphWrapper
entry = NS()
rec = sitecustomize.EVENTS.recorder
wrapper = BreakableCUDAGraphWrapper()
for i in range(2):
    wrapper._capture(entry, (lambda: rec.start("attention", layer=i),), {})
    rpc(1+2*i, "execute_model", batch)
    assert entry.capture.replay() == 42
    rpc(2+2*i, "sample_tokens", None)
rpc(5, "execute_model", batch)
assert BreakableCUDAGraphCapture().replay() == 42
rpc(6, "sample_tokens", None)
proc.shutdown()
""", f)
    rows = read(tmp_path)
    captures = [r for r in rows if r["event"] == "capture"]
    assert [(r["operations"][0]["layer"], r["segments"], r["breaks"]) for r in captures] == [(0, 3, 2), (1, 3, 2)]
    a, b, unknown = [r for r in rows if r["event"] == "result"]
    assert [r["ranges"][1]["graph"] for r in (a, b)] == [1, 2]
    assert unknown["error"] == "replay:KeyError" and rows[-1]["dropped"] == 1


def runtime():
    if "RECIPE_TEST_VLLM_RUNTIME" not in os.environ:
        pytest.skip("set RECIPE_TEST_VLLM_RUNTIME to the unpacked nightly image")
    root = Path(os.environ["RECIPE_TEST_VLLM_RUNTIME"])
    return next(root.glob("rootfs/usr/local/lib/python3*/dist-packages/vllm"))


def method_source(path, cls, method):
    source = (runtime().parent / path).read_text()
    owner = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == cls)
    fn = next(n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name == method)
    return ast.unparse(fn)


def test_runtime_patch_targets():
    # Construct an inert module surface from the pinned source, including imported aliases.
    root = runtime()
    hook = base.load_hook()
    hook.PATCHES.clear()
    device.install(hook)
    for name, patch in hook.PATCHES.items():
        path = root.joinpath(*name.split(".")[1:]).with_suffix(".py")
        mod = NS()
        for node in ast.parse(path.read_text()).body:
            if isinstance(node, ast.FunctionDef):
                setattr(mod, node.name, lambda: None)
            if isinstance(node, ast.ClassDef):
                setattr(mod, node.name, type(node.name, (), {n.name: lambda: None for n in node.body
                                                            if isinstance(n, ast.FunctionDef)}))
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    setattr(mod, alias.asname or alias.name, lambda: None)
        if name.endswith(".model_runner"):
            assert hasattr(mod, "StepTimingCollector")
            method_source(GPU + "async_utils.py", "StepTimingCollector", "record_batch")
            mod.StepTimingCollector = NS(record_batch=lambda: None)
        if name.endswith(".amd.model"):
            method_source("vllm/models/deepseek_v4/amd/model.py", "DeepseekV4MoE", "_forward_mega_moe_routed")
            mod.DeepseekV4MoE._forward_mega_moe_routed = lambda: None
        patch(mod)
    assert "while self._handle_shutdown()" in method_source(CORE, "DPEngineCoreProc", "run_busy_loop")
    assert "engine_core.shutdown()" in method_source(CORE, "EngineCoreProc", "run_engine_core")
    assert "worker.shutdown()" in method_source(MP, "WorkerProc", "worker_main")


def test_runtime_shutdown_and_admission(tmp_path, monkeypatch):
    # Run the pinned abort branch and DP loop, with no vLLM imports or sockets. Teardown never returns.
    f = files()
    f[CORE] += """
from types import SimpleNamespace as NS
EngineShutdownState = NS(RUNNING=0, REQUESTED=1, SHUTTING_DOWN=2)
RequestStatus = NS(FINISHED_ABORTED=NS(name="FINISHED_ABORTED"))
logger = NS(info=lambda *a: None)
fault_tolerant_wrapper = lambda fn: fn
""" + method_source(CORE, "EngineCoreProc", "_handle_shutdown") + """
EngineCoreProc._handle_shutdown = _handle_shutdown
""" + method_source(CORE, "DPEngineCoreProc", "run_busy_loop") + """
DPEngineCoreProc.run_busy_loop = run_busy_loop
"""
    f["vllm/v1/core/kv_cache_manager.py"] = """
class KVCacheManager:
    def get_num_free_blocks(self):
        return 1
    def allocate_slots(self, request, num_new_tokens, **kwargs):
        return None if num_new_tokens > 3 else "PRIVATE"
"""
    f[SCHED] = f[SCHED].replace("self._update_after_schedule(self.batch)", """
        from vllm.v1.core.kv_cache_manager import KVCacheManager
        r = self.waiting.pop()
        self._handle_blocked_waiting_request(r)
        self._get_local_prefix_cache_hit(r)
        kv = KVCacheManager()
        assert kv.allocate_slots(r, 5, reserved_blocks=1) is None
        assert kv.allocate_slots(r, self._clip_prefill_chunk_end(r, 5, 5), num_new_computed_tokens=5) == "PRIVATE"
        self.running.append(r)
        self._update_after_schedule(self.batch)""").replace(
        "for r in request_ids if", "for r in list(self.requests) if")
    driver = CONFIG + """
import os, queue
from vllm.v1.engine.core import DPEngineCoreProc
from vllm.v1.core.sched.scheduler import Scheduler
DPEngineCoreProc.cfg = cfg
core = DPEngineCoreProc()
s = core.scheduler = Scheduler()
s.running, s.waiting, s.kv_holding_waiting, s.async_kv_waiting, s.deferred_waiting = [], [], [], [], []
s.max_num_active_reqs, s.max_num_running_reqs, s.max_num_scheduled_tokens, s.current_step = 160, 192, 32768, 21
req = NS(request_id="wire", external_req_id="credit", client_index=1, current_wave=7,
         data_parallel_rank=None, arrival_time=3.5, prompt_token_ids=["PRIVATE"], max_tokens=4,
         num_prompt_tokens=8, num_computed_tokens=5, status=NS(name="WAITING"),
         is_prefill_chunk=False, num_output_placeholders=0, num_preemptions=0, replay_start=0,
         prefill_stats=NS(num_local_cached_tokens=5, num_external_cached_tokens=0, num_computed_tokens=3))
core._report_idle(True)
entry = core.preprocess_add_request(req)
core.input_queue.put_nowait((NS(name="ADD"), entry))
core._handle_client_request(*core.input_queue.get_nowait())
s.waiting.append(req)
s.batch = NS(num_scheduled_tokens={"wire":3}, scheduled_new_reqs=[NS(req_id="wire")],
             scheduled_spec_decode_tokens={}, preempted_req_ids=None)
s.schedule()
out = NS(req_ids=["wire"], sampled_token_ids=[["PRIVATE"]*4], num_drafted_tokens_per_req=[5],
         num_verified_tokens_per_req=[4], groups={})
s.update_from_output(s.batch, out)
core.shutdown_state = 1
core.vllm_config = NS(shutdown_timeout=0)
core.has_work = lambda: False
core._send_abort_outputs = lambda requests: None
s.get_num_unfinished_requests = lambda: 1
s.get_ec_connector = lambda: None
try:
    core.run_busy_loop()
except SystemExit:
    os._exit(0)
raise AssertionError("loop returned")
"""
    f[CORE] = f[CORE].replace("self.dp_rank = 0", "self.dp_rank = 3")
    proc = run(tmp_path, driver, f)
    assert not proc.stderr
    rows, old = read(tmp_path), primary(tmp_path)
    assert rows[-1]["reason"] == "drained" and rows[-1]["dropped"] == 0
    assert old[-1]["phase"] == "close" and old[-1]["live"] == old[-1]["dropped"] == 0
    assert [r["event"] for r in rows[1:-1]] == ["idle", "arrival", "enqueue", "dequeue", "handle", "add", "plan"]
    receive, add, schedule = old[1:4]
    assert receive["external"] == "credit" and add["receive"] == receive["seq"]
    assert all(r["receive"] == receive["seq"] for r in rows[2:6])
    assert rows[6]["key"] == add["seq"] and rows[7]["b"] == schedule["seq"]
    assert rows[7]["waiting"] == [[add["seq"]], [], []]
    assert (rows[7]["capacity"], rows[7]["slots"], rows[7]["budget"]) == (160, 192, 32768)
    assert rows[7]["choices"] == [
        ["ready", 3, True], ["prefix", 3, None, 5, 4, False],
        ["slots", 3, 5, 0, 0, 0, False, 1, 1, 1, False], ["clip", 3, 5, 5, 3],
        ["slots", 3, 3, 5, 0, 0, False, 0, 1, 1, True],
    ]
    assert schedule["admitted"][0][-1] == [5, 0, 3] and old[4]["rows"][0][1:6] == [5, 4, 4, 4, None]
    monkeypatch.syspath_prepend(str(base.HOOK.parents[2] / "tokenspeed" / "serving"))
    import batch_log
    path, = tmp_path.glob("events-*")
    for end in (None, 1):
        assert list(batch_log._observer_events(path, 3, "core", Counter(), prefix_end=end)) == old
    path.write_text("".join(json.dumps(r) + "\n" for r in old[:-1]))
    with pytest.raises(ValueError, match="missing close"):
        list(batch_log._observer_events(path, 3, "core", Counter()))
    with pytest.raises(ValueError, match="missing close"):
        list(batch_log._observer_events(path, 3, "core", Counter(), prefix_end=1))


def test_runtime_worker_closes_before_destroy(tmp_path):
    f = files()
    f[MP] += """
import os
def destroy_model_parallel(): os._exit(0)
""" + method_source(MP, "WorkerProc", "shutdown") + """
WorkerProc.shutdown = shutdown
"""
    proc = run(tmp_path, WORKER + """
proc.rpc_broadcast_mq = proc.worker_response_mq = None
proc.worker.shutdown = lambda: None
""" + SERVE, f)
    assert not proc.stderr
    assert read(tmp_path)[-1]["reason"] == "shutdown"
    assert primary(tmp_path)[-1]["phase"] == "close"
    assert "vllm-step dp=" in proc.stdout


def test_queue_full_is_counted_and_never_waits():
    import queue
    import threading
    rec = device.Recorder.__new__(device.Recorder)
    rec.rows = queue.Queue(1)
    rec.lock = threading.Lock()
    rec.closing = threading.Event()
    rec.seq = rec.dropped = rec.rank = rec.pid = 0
    rec.role = "core"
    rec.outputs = set()
    rec.write("open")
    rec.write("lost")
    assert rec.rows.get_nowait()["seq"] == 1
    rec.write("close")
    last = rec.rows.get_nowait()
    assert last["seq"] == 3 and last["dropped"] == 1


def test_refuse_wrong_layout_and_reused_path(tmp_path):
    proc = run(tmp_path, WORKER.replace("data_parallel_size=8", "data_parallel_size=4") + SERVE)
    assert "ValueError" in proc.stderr and primary(tmp_path)[-1]["dropped"]
    assert not (tmp_path / "device").exists()
    path = tmp_path / "device" / f"core-3-{os.getpid()}.jsonl"
    path.parent.mkdir()
    path.write_text("preserved")
    with pytest.raises(FileExistsError):
        device.Recorder(tmp_path, "core", 3, 8, REV)
    assert path.read_text() == "preserved"


def test_runtime_failure_status_after_get(tmp_path):
    f = files()
    f[MP] += """
from types import SimpleNamespace as NS
from vllm.v1.worker.gpu.async_utils import AsyncOutput as AsyncModelRunnerOutput
class ExceptionWithKVConnectorOutput(Exception): pass
logger = NS(exception=lambda *a: None)
Any = object
WorkerProc.ResponseStatus = NS(FAILURE=NS(name="FAILURE"), SUCCESS=NS(name="SUCCESS"))
""" + method_source(MP, "WorkerProc", "enqueue_output") + """
WorkerProc.enqueue_output = enqueue_output
"""
    run(tmp_path, WORKER + """
from vllm.v1.executor.multiproc_executor import MessageQueue
proc.worker_response_mq = MessageQueue()
calls = []
def fail():
    calls.append(1)
    raise ValueError("PRIVATE")
out = AsyncOutput(None)
out.get_output = fail
out.get_kv_connector_output = lambda: None
proc.handle_output(out, 42)
proc.enqueue_output(out, 42)
assert calls == [1]
proc.shutdown()
""", f)
    rows = read(tmp_path)
    sent, = [r for r in rows if r["event"] == "response"]
    assert sent["rpc"] == 42 and sent["status"] == "FAILURE"
    assert rows[-1]["dropped"] == 0


def test_async_output_still_in_queue(tmp_path):
    run(tmp_path, WORKER + "proc.handle_output(None, 52)\nproc.shutdown()\n")
    close = read(tmp_path)[-1]
    assert close["pending_outputs"] == [52] and close["dropped"] == 1


def test_clock_failure_keeps_engine_timing(tmp_path):
    run(tmp_path, WORKER + """
rpc(71, "execute_model", batch)
rpc(75, "sample_tokens", None)
timer = proc.worker.iteration_timer
first = timer.take_ready()
assert [r.iteration_index for r in first] == [0]
import sitecustomize
sitecustomize.OUT.put = lambda line: 1 / 0
rpc(72, "execute_model", batch)
rpc(76, "sample_tokens", None)
assert [r.iteration_index for r in timer.take_ready()] == [1]
proc.shutdown()
""")
    close = read(tmp_path)[-1]
    assert close["unread"] == [1] and close["dropped"] == 1


def test_quantized_shapes_and_optional_route(tmp_path, monkeypatch):
    f = files()
    model = "vllm/models/deepseek_v41/amd/"
    for root in ("vllm/models/", "vllm/models/deepseek_v41/", model):
        f[root + "__init__.py"] = ""
    f[model + "akr_attn.py"] = """
def dense_gemm(layer, hidden):
    return None if hasattr(hidden, "_rocm_mxfp8_input") else hidden
"""
    f[model + "rocm.py"] = """
from . import akr_attn
def execute_in_parallel(*args): pass
class DeepseekV41ROCMAiterMLAAttention:
    def forward(self): pass
    def _forward_decode(self): pass
    def _forward_prefill(self): pass
    def _fused_wqa_wkv_gemm(self, hidden_states):
        return akr_attn.dense_gemm(self, hidden_states)
"""
    run(tmp_path, WORKER + """
from vllm.models.deepseek_v41.amd.rocm import DeepseekV41ROCMAiterMLAAttention
layer = DeepseekV41ROCMAiterMLAAttention()
layer.fused_wqa_wkv = NS(input_size=8, output_size=12, quant_method=object())
layer.layer_id = 5
x = NS(shape=(29822, 8), stride=lambda: (8, 1), dtype="bf16")
rpc(71, "execute_model", batch)
assert layer._fused_wqa_wkv_gemm(x) is x
x._rocm_mxfp8_input = NS(data=NS(shape=x.shape), scale=NS(shape=(29822, 1), dtype="scale"))
assert layer._fused_wqa_wkv_gemm(x) is None
rpc(75, "sample_tokens", None)
proc.shutdown()
""", f)
    rows = read(tmp_path)
    outer, plain, used, quant, fallback = next(r["ranges"] for r in rows if r["event"] == "result")
    assert outer["name"] == "iteration" and plain["shape"] == quant["codes"] == [29822, 8]
    assert [plain[k] for k in ("layer", "n", "k", "stride")] == [5, 12, 8, [8, 1]]
    assert quant["scales"] == [29822, 1] and used["used"] and not fallback["used"]
    assert rows[-1]["dropped"] == 0
    monkeypatch.syspath_prepend(str(base.HOOK.parents[2] / "tokenspeed" / "serving"))
    import batch_log
    path, = tmp_path.glob("events-*")
    for end in (None, 1):
        assert list(batch_log._observer_events(path, 3, "worker", Counter(), prefix_end=end)) == primary(tmp_path)


def test_writer_rejects_nonfinite_metadata(tmp_path):
    recorder = device.Recorder(tmp_path, "core", 3, 8, REV)
    recorder.write("bad", value=float("nan"))
    recorder.close("drained", NS(dropped=0, seq=1, pending=set()))
    path, = (tmp_path / "device").glob("*.jsonl")
    first, last = [json.loads(line) for line in path.read_text().splitlines()]
    assert first["seq"] == 1 and last["seq"] == 3 and last["dropped"] == 1


@pytest.mark.parametrize("role", ["core", "worker"])
def test_writer_burst(tmp_path, monkeypatch, role):
    """Hold the consumer off CPU through an admission wave or 22 paired RPCs."""
    import threading

    ready = threading.Event()
    drained = threading.Event()
    drain = device.Recorder._drain

    def delayed(rec, file):
        assert ready.wait(10)
        drain(rec, file)

    monkeypatch.setattr(device.Recorder, "_drain", delayed)
    rec = device.Recorder(tmp_path, role, 3, 8, REV)
    if role == "core":
        for i in range(120):
            rec.write("arrival", receive=i, requested_rank=3, wave=1, arrival_time=10.0)
            rec.write("enqueue", receive=i, wave=1, start_ns=10)
            rec.write("dequeue", receive=i, wave=1, start_ns=20)
            rec.write("handle", receive=i, wave=1)
            rec.write("add", key=i, depths=[0, i + 1, 0, 0, 0], status="WAITING")
    else:
        for i in range(22):
            for rpc in (2 * i, 2 * i + 1):
                rec.write("rpc", rpc=rpc, method="sample_tokens" if rpc % 2 else "execute_model")
                if rpc % 2:
                    rec.write("submit", dispatch=i, inputs={"scheduled": [6] * 120, "order": list(range(120))})
                rec.write("produced", rpc=rpc, failed=False)
                rec.write("rpc_return", rpc=rpc, start_ns=10)
                if rpc % 2:
                    rec.write("get", rpc=rpc)
                rec.write("response", rpc=rpc, status="SUCCESS")
                rec.write("reply", rpc=rpc, input_exception=False)
            rec.write("result", dispatch=i, error=None,
                      ranges=[dict(name="full", duration_ms=1.0, stream=1, graph=j) for j in range(32)])
    attempted = rec.seq
    # Release and drain before closing so even an overflowing old writer can report losses.
    get = rec.rows.get

    def observed_get(*args, **kwargs):
        row = get(*args, **kwargs)
        if rec.rows.empty():
            drained.set()
        return row

    monkeypatch.setattr(rec.rows, "get", observed_get)
    ready.set()
    assert drained.wait(5)
    rec.close("drained" if role == "core" else "shutdown", NS(dropped=0, seq=1, pending=set()))
    path, = (tmp_path / "device").glob("*.jsonl")
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    assert not rec.writer.is_alive() and rows[-1]["event"] == "close"
    assert rows[-1]["dropped"] == attempted + 1 - len(rows)
    assert rows[-1]["dropped"] == 0
    assert [row["seq"] for row in rows] == list(range(1, attempted + 2))
    assert rows[-1]["pending_outputs"] == []


def test_footer_after_saturation(tmp_path, monkeypatch):
    import threading

    ready = threading.Event()
    drain = device.Recorder._drain

    def delayed(rec, file):
        assert rec.closing.wait(5)
        ready.set()
        drain(rec, file)

    monkeypatch.setattr(device.Recorder, "_drain", delayed)
    monkeypatch.setitem(device.QUEUE_SIZE, "core", 2)
    rec = device.Recorder(tmp_path, "core", 3, 8, REV)
    rec.write("idle")
    rec.write("idle")
    rec.close("drained", NS(dropped=0, seq=1, pending=set()))
    assert ready.is_set() and not rec.writer.is_alive()
    path, = (tmp_path / "device").glob("*.jsonl")
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    assert [r["seq"] for r in rows] == [1, 2, 4]
    assert rows[-1]["event"] == "close" and rows[-1]["dropped"] == 1
