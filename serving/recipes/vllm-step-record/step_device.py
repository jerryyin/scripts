"""Opt-in admission and stream observations for vllm-step-record. See README.md for the wire format."""

import json
import math
import os
import queue
import sys
import threading
import time
import weakref
from collections import Counter, deque
from functools import wraps

MAX_PENDING = 8
MAX_RANGES = 1024
MAX_OUTPUTS = 256
QUEUE_SIZE = {"core": 2048, "worker": 1024}
MAX_CHOICES = 4096


def anchor():
    return (time.monotonic_ns(), time.time_ns(), time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW), time.monotonic_ns())


def _shape(x):
    result = dict(input_type=type(x).__name__)
    x = getattr(x, "layer_input", x)
    if hasattr(x, "shape"):
        result.update(shape=tuple(x.shape), stride=x.stride(), dtype=str(x.dtype))
    codes = getattr(x, "_rocm_mxfp8_input", None)
    if codes is not None:
        result.update(codes=tuple(codes.data.shape), scales=tuple(codes.scale.shape), scale_dtype=str(codes.scale.dtype))
    return result


def _desc(desc):
    return [desc.cg_mode.name, desc.num_reqs, desc.num_tokens, desc.uniform_token_count, desc.max_query_len,
            desc.num_ubatches]


def _depths(scheduler):
    return [len(scheduler.running), len(scheduler.waiting), len(scheduler.kv_holding_waiting),
            len(scheduler.async_kv_waiting), len(scheduler.deferred_waiting)]


class _Step:
    """One dispatch, possibly split across two worker RPCs. No model inputs survive submission."""

    def __init__(self, dispatch, rpc, batch):
        self.key = dict(dispatch=dispatch, rpc=rpc, i=None)
        self.meta = dict(before=anchor(), dummy=batch is None, empty=batch is not None and
                         not batch.total_num_scheduled_tokens, descriptors=[], votes=[])
        self.markers = []
        self.last_pending = self.observed = self.error = None
        self.outer = self.previous = None

    def fail(self, reason):
        if self.error is None:
            self.error = reason

    @staticmethod
    def record(cuda, stream):
        event = cuda.Event(enable_timing=True)
        start = time.monotonic_ns()
        event.record(stream)
        return event, (start, time.monotonic_ns())

    def start(self, cuda, stream, row):
        if self.error:
            return
        if len(self.markers) >= MAX_RANGES:
            self.fail("range_limit")
            return
        first, row["record_start_ns"] = self.record(cuda, stream)
        slot = [row, first, None]
        self.markers.append(slot)
        row["begin_ns"] = time.monotonic_ns()
        return slot, stream

    def end(self, cuda, handle):
        if handle is not None:
            (row, first, _), stream = handle
            row["return_ns"] = time.monotonic_ns()
            handle[0][2], row["record_end_ns"] = self.record(cuda, stream)

    def poll(self):
        now = time.monotonic_ns()
        if not all(last.query() and first.query() for row, first, last in self.markers):
            self.last_pending = now
            return False
        self.observed = time.monotonic_ns()
        if self.previous is not None:
            dispatch, event = self.previous
            gap = event.elapsed_time(self.markers[0][1])
            if not math.isfinite(gap) or gap < 0:
                self.fail("invalid_gap")
                return True
            self.markers[0][0].update(previous_dispatch=dispatch, gap_ms=gap)
        origins = {}
        for row, first, last in self.markers:
            origin = origins.setdefault(row["stream"], first)
            offset = 0.0 if origin is first else origin.elapsed_time(first)
            duration = first.elapsed_time(last)
            if not all(math.isfinite(t) and t >= 0 for t in (duration, offset)):
                self.fail("invalid_time")
                break
            row.update(duration_ms=duration, offset_ms=offset)
        return True


class Recorder:
    def __init__(self, directory, role, rank, peers, revision):
        self.rank, self.role, self.pid = rank, role, os.getpid()
        self.seq = self.dropped = self.submitted = self.results = self.generation = 0
        self.counts = Counter()
        self.step = self.capture = self.rpc = self.schedule = None
        self.pending = deque()
        self.outputs = set()
        self.previous = None
        self.graphs = weakref.WeakKeyDictionary()
        self.lock = threading.Lock()
        self.rows = queue.Queue(QUEUE_SIZE[role])
        self.closing = threading.Event()
        path = os.path.join(directory, "device")
        os.makedirs(path, mode=0o700, exist_ok=True)
        name = os.path.join(path, f"{role}-{rank}-{self.pid}.jsonl")
        file = open(name, "xb", buffering=131072, opener=lambda p, flags: os.open(p, flags, 0o600))
        self.writer = threading.Thread(target=self._drain, args=(file,), daemon=True, name="step-record")
        self.writer.start()
        self.write("open", peers=peers, revision=revision, engine="vllm")

    def _drain(self, file):
        last = time.monotonic()
        try:
            with file:
                while True:
                    try:
                        row = self.rows.get(timeout=0.1)
                    except queue.Empty:
                        if not self.closing.is_set() or not self.rows.empty():
                            file.flush()
                            continue
                        row = self.footer
                    if row["event"] == "close":
                        # Earlier rows may have failed to encode after close was queued.
                        row["dropped"] = self.dropped
                    try:
                        file.write((json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n").encode())
                        if row["event"] == "open" or time.monotonic() - last >= 1:
                            file.flush()
                            last = time.monotonic()
                    except (TypeError, ValueError):
                        self.lost("encoding")
                    if row["event"] == "close":
                        return
        except OSError:
            self.lost("write")

    def lost(self, reason):
        with self.lock:
            self.dropped += 1
            if self.dropped == 1:
                print(f"step device observer lost data: {reason}", file=sys.stderr)

    def write(self, event, **fields):
        with self.lock:
            if self.closing.is_set():
                return
            if event == "produced":
                if len(self.outputs) >= MAX_OUTPUTS or fields["rpc"] in self.outputs:
                    self.dropped += 1
                else:
                    self.outputs.add(fields["rpc"])
            elif event == "response":
                self.outputs.discard(fields["rpc"])
            elif event == "close":
                fields["pending_outputs"] = sorted(self.outputs)
                if self.outputs:
                    self.dropped += 1
            self.seq += 1
            row = dict(v=1, role=self.role, rank=self.rank, pid=self.pid, tid=threading.get_native_id(),
                       event=event, seq=self.seq, dropped=self.dropped, anchor=anchor(), **fields)
            try:
                self.rows.put_nowait(row)
            except queue.Full:
                if event == "close":
                    # Keep one terminal slot even if the final data row filled the queue.
                    self.footer = row
                else:
                    self.dropped += 1
            if event == "close":
                self.closing.set()

    def arrival(self, receive, request):
        self.write("arrival", receive=receive, requested_rank=request.data_parallel_rank,
                   wave=request.current_wave, arrival_time=request.arrival_time)

    def admitted(self, key, scheduler, request, start):
        self.write("add", key=key, start_ns=start, status=request.status.name, depths=_depths(scheduler),
                   max_tokens=request.max_tokens)

    def scheduling(self, scheduler, live):
        depths = _depths(scheduler)
        if sum(depths) > MAX_CHOICES:
            raise ValueError("queue_limit")
        self.schedule = dict(depths=depths, choices=[], budget=scheduler.max_num_scheduled_tokens,
                             capacity=scheduler.max_num_active_reqs, slots=scheduler.max_num_running_reqs,
                             running=[[live.get(r.request_id), r.num_computed_tokens, r.num_prompt_tokens,
                                       r.num_output_placeholders, r.next_decode_eligible_step] for r in scheduler.running],
                             deferred=[live.get(r.request_id) for r in scheduler.deferred_waiting],
                             hold=scheduler.prefill_hold.hold if scheduler.prefill_hold else None,
                             waiting=[[live.get(r.request_id) for r in q] for q in
                                      (scheduler.waiting, scheduler.kv_holding_waiting, scheduler.async_kv_waiting)])

    def choice(self, *fields):
        if self.schedule is not None:
            choices = self.schedule["choices"]
            if len(choices) >= MAX_CHOICES:
                raise ValueError("choice_limit")
            choices.append(fields)

    def scheduled(self, b, scheduler):
        snapshot, self.schedule = self.schedule, None
        self.write("plan", b=b, step=scheduler.current_step, after=_depths(scheduler), **snapshot)

    def receiving(self, rpc_request):
        rpc, method, _, _, reply_rank = rpc_request
        self.rpc = method if method in ("execute_model", "sample_tokens", "execute_dummy_batch") else "other"
        self.write("rpc", rpc=rpc, method=self.rpc, reply_rank=reply_rank)
        self.poll()

    def begin(self, dispatch, rpc, batch):
        self.poll()
        if self.step is not None:
            self.step.fail("overwritten")
            self.submit()
        self.step = step = _Step(dispatch, rpc, batch)
        step.meta["method"] = self.rpc
        previous, self.previous = self.previous, None
        if len(self.pending) >= MAX_PENDING:
            step.fail("pending_limit")
            return
        try:
            step.outer = self.start("iteration")
            if previous and step.outer and previous[0] == step.markers[0][0]["stream"]:
                step.previous = previous[1:]
        except Exception:
            step.fail("start_marker")

    def sampling(self, rpc):
        self.step.key["sample_rpc"] = rpc
        self.step.meta["sample_entry"] = anchor()

    def index(self, index):
        self.step.key["i"] = index
        self.step.meta["timer_ns"] = time.monotonic_ns()

    def agreement(self, tensor):
        if self.step and tensor.device.type == "cpu" and tuple(tensor.shape) == (7, 8):
            # The synchronizer overwrites row zero with padded sizes after the reduction returns.
            self.step.meta["votes"].append(tensor.tolist())

    def descriptor(self, model, result, requests, tokens):
        if self.step:
            desc, sync = result
            counts = None
            if sync is not None:
                sizes = sync.num_tokens_across_dp
                if sizes.device.type != "cpu":
                    raise ValueError("device agreement")
                counts = [sizes.tolist(), sync.num_reqs, sync.skip_drafts, sync.eager]
            self.step.meta["descriptors"].append([model, requests, tokens, _desc(desc), counts])

    def inputs(self, batch, so):
        if self.step:
            order = {rid: i for i, rid in enumerate(so.num_scheduled_tokens)}
            drafts = batch.num_draft_tokens_per_req
            single = batch.prefill_runs_as_decode_np
            self.step.meta["inputs"] = dict(order=[order[r] for r in batch.req_ids],
                                            slots=batch.idx_mapping_np.tolist(),
                                            drafts=drafts.tolist() if drafts is not None else None,
                                            as_decode=single.tolist() if single is not None else None,
                                            scheduled=batch.num_scheduled_tokens.tolist(),
                                            computed=batch.num_computed_tokens_np.tolist(),
                                            prefill=batch.num_computed_prefill_tokens_np.tolist(),
                                            lengths=batch.prefill_len_np.tolist(),
                                            offsets=batch.query_start_loc_np.tolist(),
                                            logits=batch.cu_num_logits_np.tolist())

    def start(self, name, stream=None, **fields):
        if self.step is None and self.capture is None:
            return
        if stream is None:
            stream = self.cuda.current_stream()
        row = dict(name=name, stream=stream.stream_id, handle=getattr(stream, "cuda_stream", None), **fields)
        if self.capture is not None:
            if len(self.capture) >= MAX_RANGES:
                raise ValueError("capture_limit")
            self.capture.append(row)
            return row
        if self.cuda.is_current_stream_capturing():
            self.step.fail("unknown_capture")
            return
        return self.step.start(self.cuda, stream, row)

    def end(self, handle):
        if self.step is not None and handle is not None and not isinstance(handle, dict):
            self.step.end(self.cuda, handle)

    def captured(self, graph, kind, operations, **fields):
        self.generation += 1
        self.graphs[graph] = self.generation
        self.write("capture", graph=self.generation, kind=kind, operations=operations, **fields)

    def submit(self):
        step = self.step
        if step is None:
            return
        try:
            self.end(step.outer)
        except Exception:
            step.fail("end_marker")
        self.step = None
        if not step.markers:
            step.fail("no_markers")
        if step.key["i"] is None and not step.meta["empty"] and step.meta["method"] != "other":
            step.fail("missing_index")
        if step.outer and not step.error:
            row, _, end = step.markers[0]
            self.previous = row["stream"], step.key["dispatch"], end
        self.submitted += 1
        self.counts[step.meta["method"]] += 1
        self.write("submit", after=anchor(), **step.key, **step.meta)
        self.pending.append(step)
        self.poll()

    def poll(self, closing=False):
        for _ in range(len(self.pending)):
            step = self.pending.popleft()
            if not step.error:
                try:
                    if not step.poll():
                        if not closing:
                            self.pending.append(step)
                            continue
                        step.fail("pending_at_close")
                except Exception:
                    step.fail("marker_query")
            if step.error:
                self.lost(step.error)
            self.results += 1
            self.write("result", **step.key, error=step.error, observed_ns=step.observed,
                       last_pending_ns=step.last_pending, ranges=[r for r, _, _ in step.markers])

    def close(self, reason, events):
        self.poll(closing=True)
        if self.step or self.capture is not None or self.schedule is not None or events.dropped:
            self.lost("incomplete")
        self.write("close", reason=reason, submitted=self.submitted, results=self.results, counts=dict(self.counts),
                   interrupted=self.step.key if self.step else None, unread=sorted(events.pending),
                   primary_seq=events.seq, primary_dropped=events.dropped)
        self.writer.join(timeout=2)
        if self.writer.is_alive() or self.dropped:
            print("step device observer incomplete", file=sys.stderr)


def connect(events, process, config, watch):
    pc = config.parallel_config
    if (pc.tensor_parallel_size, pc.pipeline_parallel_size, pc.data_parallel_size) != (1, 1, 8) or not 0 <= events.dp < 8:
        raise ValueError("expected TP1 PP1 DP8")
    events.recorder = Recorder(os.environ["STEP_RECORD_EVENTS_DIR"], events.role, events.dp, pc.data_parallel_size,
                               os.environ["STEP_RECORD_DEVICE"])
    if events.role == "worker":
        import torch
        events.recorder.cuda = torch.cuda
        return

    # Save the receive key before enqueue. The main thread may accept the request before put_nowait returns.
    def message(e, item):
        kind, value = item
        if kind.name == "ADD":
            return dict(receive=e.intake.get(id(value[0])), wave=value[1])
        if kind.name == "ABORT":
            return dict(abort=[e.live.get(rid) for rid in value])

    def queued(e, start, key, result, item):
        if key:
            e.detail("write", "enqueue", start_ns=start, **key)

    def dequeued(e, start, _, result, *args, **kwargs):
        key = message(e, result)
        if key:
            e.detail("write", "dequeue", start_ns=start, **key)

    watch(process.input_queue, "put_nowait", message, queued)
    watch(process.input_queue, "get", after=dequeued)


def _core(mod, watch):
    def drained(e, start, _, running, core):
        if running is False:
            e.close("drained")

    def idle(e, core, idle):
        if idle != core._reported_idle:
            e.detail("write", "idle", idle=idle)

    def handle(e, core, request_type, request):
        if request_type.name == "ADD":
            e.detail("write", "handle", receive=e.intake.get(id(request[0])), wave=request[1])

    watch(mod.EngineCoreProc, "_handle_shutdown", after=drained)
    watch(mod.EngineCoreProc, "_report_idle", idle)
    watch(mod.DPEngineCoreProc, "_handle_client_request", handle)


def _scheduler(mod, watch):
    def clip(e, start, _, result, scheduler, request, num_computed_tokens, num_new_tokens):
        e.detail("choice", "clip", e.live.get(request.request_id), num_computed_tokens, num_new_tokens, result)

    def prefix(e, start, _, result, scheduler, request, max_cache_hit_length=None):
        e.detail("choice", "prefix", e.live.get(request.request_id), max_cache_hit_length, *result[1:])

    def ready(e, start, _, result, scheduler, request):
        e.detail("choice", "ready", e.live.get(request.request_id), result)

    def threshold(e, start, _, result, scheduler, num_eligible_reqs):
        e.detail("choice", "threshold", num_eligible_reqs, result)

    watch(mod.Scheduler, "_effective_long_prefill_threshold", after=threshold)
    watch(mod.Scheduler, "_clip_prefill_chunk_end", after=clip)
    watch(mod.Scheduler, "_get_local_prefix_cache_hit", after=prefix)
    watch(mod.Scheduler, "_handle_blocked_waiting_request", after=ready)


def _cache(mod, watch):
    def free(e, manager, *args, **kwargs):
        return manager.get_num_free_blocks()

    def allocated(e, start, before, blocks, manager, request, num_new_tokens, num_new_computed_tokens=0,
                  new_computed_blocks=None, num_lookahead_tokens=0, num_external_computed_tokens=0,
                  delay_cache_blocks=False, num_encoder_tokens=0, full_sequence_must_fit=False, reserved_blocks=0,
                  **kwargs):
        e.detail("choice", "slots", e.live.get(request.request_id), num_new_tokens, num_new_computed_tokens,
                 num_external_computed_tokens, num_lookahead_tokens, full_sequence_must_fit, reserved_blocks,
                 before, manager.get_num_free_blocks(), blocks is not None)

    watch(mod.KVCacheManager, "allocate_slots", free, allocated)


def _hold(mod, watch):
    def decision(e, start, _, result, policy, rows):
        e.detail("write", "hold", rpc=e.last_rpc, start_ns=start, reason=result, hold=policy.hold,
                 rows=[list(row) for row in rows])

    watch(mod.PrefillHoldPolicy, "update", after=decision)


def _rpc(mod, watch):
    def returning(e, start, _, result, proc, rpc_request):
        e.detail("write", "rpc_return", rpc=rpc_request[0], start_ns=start)

    def reply(e, start, _, result, proc, output, call_id=0):
        e.detail("write", "reply", rpc=call_id, start_ns=start, input_exception=isinstance(output, Exception))

    def produced(e, proc, output, call_id=0):
        e.detail("write", "produced", rpc=call_id, failed=isinstance(output, Exception))

    watch(mod.WorkerProc, "_execute_worker_rpc", after=returning)
    watch(mod.WorkerProc, "handle_output", produced)
    watch(mod.WorkerProc, "enqueue_output", after=reply)


def _worker(mod, watch):
    def returned(e, start, _, result, worker, scheduler_output):
        if not scheduler_output.total_num_scheduled_tokens:
            e.detail("submit")
        elif e.recorder and e.recorder.step:
            e.recorder.step.meta["execute_return"] = anchor()

    def submitted(e, *args, **kwargs):
        e.detail("submit")

    watch(mod.Worker, "execute_model", after=returned)
    watch(mod.Worker, "sample_tokens", after=submitted)
    watch(mod.Worker, "execute_dummy_batch", after=submitted)


def _range(watch, cls, method, name, fields=None, *, optional=False):
    """Mark an executed call or describe a captured one. Optional routes return None on fallback."""
    def before(e, *args, **kwargs):
        rec = e.recorder
        if rec and (rec.capture is not None or rec.step is not None):
            try:
                return rec.start(name, **(fields(rec, *args, **kwargs) if fields else {}))
            except Exception as exc:
                if rec.step:
                    rec.step.fail(f"{name}:{type(exc).__name__}")
                else:
                    rec.lost(f"capture:{name}:{type(exc).__name__}")

    def after(e, _start, handle, result, *args, **kwargs):
        e.detail("end", handle)
        if optional and handle is not None:
            row = handle if isinstance(handle, dict) else handle[0][0]
            row["used"] = result is not None

    watch(cls, method, before, after)


def _runner(mod, watch):
    def inputs(e, start, _, result, runner, scheduler_output, *args, **kwargs):
        e.detail("inputs", result, scheduler_output)

    def dummy(e, start, _, result, runner, num_tokens, *args, **kwargs):
        if e.recorder and not e.recorder.step:
            e.detail("write", "internal_dummy", rpc=e.rpc, start_ns=start, requested=num_tokens,
                     profile=kwargs.get("is_profile", False))

    def actual(e, collector, input_batch, full_cudagraph):
        b = input_batch
        if e.recorder and e.recorder.step:
            e.recorder.step.meta["batch"] = [b.num_reqs, b.num_tokens, b.num_reqs_after_padding,
                                              b.num_tokens_after_padding, b.num_draft_tokens, b.has_prefill,
                                              b.decode_graph_eligible, full_cudagraph]

    cls = mod.GPUModelRunner
    watch(cls, "_dummy_run", after=dummy)
    watch(cls, "prepare_inputs", after=inputs)
    watch(mod.StepTimingCollector, "record_batch", actual)
    for method in ("execute_model", "prepare_inputs", "prepare_attn", "prepare_dummy_attn", "postprocess_sampled",
                   "sample_tokens"):
        _range(watch, cls, method, method)
    _range(watch, cls, "sample", "sample", lambda r, runner, hidden_states, *a, **k: _shape(hidden_states))


def _async(mod, watch):
    def output(rec, obj, *args, **kwargs):
        main = args[3] if len(args) > 3 else kwargs["main_stream"]
        copy = args[4] if len(args) > 4 else kwargs["copy_stream"]
        return dict(stream=copy, waits_for=main.stream_id)

    def wait(rec, obj, main_stream):
        return dict(stream=obj.copy_stream, waits_for=main_stream.stream_id)

    def ready(e, obj):
        e.detail("write", "get", rpc=getattr(e.reply, "rpc", None), stream=obj.copy_stream.stream_id)

    _range(watch, mod.AsyncOutput, "__init__", "output_copy", output)
    _range(watch, mod.AsyncOutput, "wait_for_stream", "output_rejoin", wait)
    watch(mod.AsyncOutput, "get_output", ready)


def _draft(mod, watch):
    def dispatched(e, start, _, result, cudagraph_manager, num_reqs, num_tokens, *args, **kwargs):
        e.detail("descriptor", "draft", result, num_reqs, num_tokens)

    def propose(rec, spec, input_batch, *args, **kwargs):
        return dict(requests=input_batch.num_reqs, tokens=input_batch.num_tokens, width=spec.num_query_per_req,
                    proposals=kwargs.get("num_speculative_tokens"))

    watch(mod, "dispatch_cg_and_sync_dp", after=dispatched)
    cls = mod.DFlashSpeculator
    _range(watch, cls, "propose", "draft", propose)
    _range(watch, cls, "_precompute_context_kv", "draft_kv",
           lambda r, obj, start, end, *a, **k: dict(first=start, limit=end))
    _range(watch, cls, "_prepare_graph_replay", "draft_stage",
           lambda r, obj, input_batch, num_graph_reqs, *a, **k: dict(capacity=num_graph_reqs))
    _range(watch, cls, "_run_model", "draft_model", lambda r, obj, num_tokens, *a, **k: dict(tokens=num_tokens))


def _draft_copy(mod, watch):
    def copy(rec, obj, input_batch, draft_tokens):
        if input_batch.has_structured_output_reqs:
            return dict(stream=obj.copy_stream, waits_for=rec.cuda.current_stream().stream_id,
                        copy=True, **_shape(draft_tokens))
        return dict(copy=False, **_shape(draft_tokens))

    _range(watch, mod.DraftTokensHandler, "set_draft_tokens", "draft_output", copy)


def _full_graphs(mod, watch, hook):
    cls = mod.CudaGraphManager
    original = cls.capture

    @wraps(original)
    def capture(self, create_forward_fn, *args, **kwargs):
        e = hook.EVENTS
        if not e or e.pid != os.getpid() or not e.recorder:
            return original(self, create_forward_fn, *args, **kwargs)
        rec = e.recorder
        templates = {}

        def factory(desc):
            forward = create_forward_fn(desc)

            def run(mode):
                if mode.name != "FULL":
                    return forward(mode)
                previous = rec.capture
                rec.capture = templates[desc] = []
                try:
                    return forward(mode)
                finally:
                    rec.capture = previous

            return run

        result = original(self, factory, *args, **kwargs)
        for desc, operations in templates.items():
            e.observe(lambda e: rec.captured(self.graphs[desc], type(self).__name__, operations, desc=_desc(desc)))
        return result

    cls.capture = capture
    _range(watch, cls, "run_fullgraph", "full",
           lambda r, obj, desc: dict(graph=r.graphs[obj.graphs[desc]], desc=_desc(desc)))
    _range(watch, cls, "run_pw_graph", "piecewise")


def _breakable(mod, watch):
    def begin(e, wrapper, entry, args, kwargs):
        if e.recorder:
            previous, e.recorder.capture = e.recorder.capture, []
            return previous

    def end(e, start, previous, result, wrapper, entry, args, kwargs):
        if e.recorder:
            ops, e.recorder.capture = e.recorder.capture, previous
            cap = entry.capture
            e.detail("captured", cap, "breakable", ops, segments=cap.num_graphs, breaks=cap.num_eager_breaks)

    watch(mod.BreakableCUDAGraphWrapper, "_capture", begin, end)
    _range(watch, mod.BreakableCUDAGraphCapture, "replay", "replay", lambda r, obj: dict(graph=r.graphs[obj]))


def _model(mod, watch):
    def layer(rec, obj, x, *args, **kwargs):
        return dict(layer=obj.attn.layer_id, **_shape(x))

    def hidden(rec, obj, hidden_states, *args, **kwargs):
        return _shape(hidden_states)

    _range(watch, mod.DeepseekV41LLMForCausalLM, "forward", "target",
           lambda r, obj, input_ids, positions, *a, **k: dict(tokens=positions.shape[0]))
    _range(watch, mod.DeepseekV4DecoderLayer, "forward", "layer", layer)
    _range(watch, mod.DeepseekV4MoE, "forward", "ffn", hidden)
    _range(watch, mod.DeepseekV4MoE, "_forward_mega_moe_routed", "routed", hidden)
    _range(watch, mod, "gather_engram_hashes", "engram_gather", lambda r, hash_ids, **k: _shape(hash_ids))


def _attention(mod, watch):
    def qkv(rec, obj, hidden_states):
        linear = obj.fused_wqa_wkv
        return dict(layer=obj.layer_id, n=linear.output_size, k=linear.input_size,
                    quantization=type(linear.quant_method).__name__, **_shape(hidden_states))

    cls = mod.DeepseekV41ROCMAiterMLAAttention
    _range(watch, cls, "forward", "attention",
           lambda r, obj, positions, hidden_states, *a, **k: dict(layer=obj.layer_id, **_shape(hidden_states)))
    _range(watch, cls, "_fused_wqa_wkv_gemm", "qkv", qkv)
    for stage in ("_forward_decode", "_forward_prefill"):
        _range(watch, cls, stage, stage[1:],
               lambda r, obj, q, *a, **k: dict(layer=obj.layer_id, ratio=obj.compress_ratio, **_shape(q)))
    _range(watch, mod, "execute_in_parallel", "parallel", _parallel)


def _experts(mod, watch):
    def operands(rec, experts, hidden_states, topk_weights, topk_ids, x_quant):
        return dict(routes=tuple(topk_ids.shape), quantized=x_quant is not None, **_shape(hidden_states))

    _range(watch, mod, "forward", "fused_ep", operands, optional=True)


def _dspark(mod, watch):
    cls = mod.DSparkSpeculator
    _range(watch, cls, "_generate_draft", "draft_generate",
           lambda r, obj, num_reqs, num_tokens_padded, *a, **k: dict(requests=num_reqs, tokens=num_tokens_padded))
    _range(watch, cls, "_sample_sequential", "draft_sample",
           lambda r, obj, num_reqs, head_hidden: dict(requests=num_reqs, **_shape(head_hidden)))


def _parallel(rec, default_fn, aux_fns, start_event, done_events, aux_streams=None, enable=False, default_first=False):
    return dict(fork_join=[s.stream_id for s, fn in zip(aux_streams or (), aux_fns) if enable and fn is not None])


def _maybe_parallel(mod, watch):
    def candidate(rec, fn0, fn1, event0, event1, aux_stream=None):
        if aux_stream is None:
            return dict(fork_join=[])
        mod = sys.modules.get("vllm.compilation.breakable_cudagraph")
        active = mod and mod.BreakableCUDAGraphCapture.is_active()
        return dict(fork_join=[] if active else [aux_stream.stream_id])

    _range(watch, mod, "maybe_execute_in_parallel", "maybe_parallel", candidate)
    if hasattr(mod, "DeepseekV4MLP"):
        _range(watch, mod.DeepseekV4MLP, "forward", "shared", lambda r, obj, x: _shape(x))
    else:
        _range(watch, mod, "execute_in_parallel", "parallel", _parallel)


def _mhc(mod, watch):
    def fork(rec, obj):
        return dict(stream=obj.stream, waits_for=rec.cuda.current_stream().stream_id)

    _range(watch, mod.MHCOverlapStream, "fork", "fork", fork)
    _range(watch, mod.MHCOverlapStream, "join", "join", lambda r, obj: dict(waits_for=obj.stream.stream_id))


def _tail(mod, watch):
    def tail(rec, obj, hidden_states, *states):
        batch = obj.replay_batch
        return dict(**_shape(hidden_states), rows=batch.rows.shape[0] if batch else None,
                    padded=batch.num_padded if batch else None, graph_path=batch is not None and batch.run_graph is not None)

    _range(watch, mod.DecoderReplayLayers, "_run", "tail", tail)


def install(hook):
    """Extend the owner's import finder only on the explicitly enabled path."""
    gpu = "vllm.v1.worker.gpu."
    model = "vllm.models.deepseek_v41."
    patches = {
        "vllm.v1.engine.core": _core,
        "vllm.v1.core.sched.scheduler": _scheduler,
        "vllm.v1.core.kv_cache_manager": _cache,
        "vllm.v1.core.sched.dp_prefill_hold": _hold,
        "vllm.v1.executor.multiproc_executor": _rpc,
        "vllm.v1.worker.gpu_worker": _worker,
        gpu + "model_runner": _runner,
        gpu + "async_utils": _async,
        gpu + "cudagraph_utils": lambda m, w: _full_graphs(m, w, hook),
        "vllm.compilation.breakable_cudagraph": _breakable,
        gpu + "spec_decode.dflash.speculator": _draft,
        gpu + "spec_decode.utils": _draft_copy,
        gpu + "spec_decode.dspark.speculator": _dspark,
        model + "amd.akr_experts": _experts,
        model + "amd.akr_attn": lambda m, w: _range(
            w, m, "dense_gemm", "amd_qkv", lambda r, layer, hidden: _shape(hidden), optional=True),
        "vllm.models.deepseek_v4.amd.model": _maybe_parallel,
        model + "attention": _maybe_parallel,
        model + "common.engram": lambda m, w: _range(
            w, m.NgramHashState, "forward", "engram_hash",
            lambda r, obj, input_ids, *a, **k: dict(tokens=input_ids.shape[0])),
        model + "amd.model": _model,
        model + "amd.rocm": _attention,
        model + "amd.mhc": _mhc,
        model + "decoder_replay_layers": _tail,
    }
    for name, patch in patches.items():
        def apply(mod, previous=hook.PATCHES.get(name), extra=patch):
            if previous:
                previous(mod)
            extra(mod, hook._watch)

        hook.PATCHES[name] = apply
