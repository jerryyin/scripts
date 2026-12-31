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
QUEUE_SIZE = {"core": 2048, "worker": 1024, "prefix": 512}
PREFIX_BYTES = 128 << 30
MAX_BLOCKS = 262144
MAX_QUEUED_VALUES = 2097152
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
    queue_type = queue.Queue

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
        self.rows = self.queue_type(QUEUE_SIZE[role])
        self.closing = threading.Event()
        path = os.path.join(directory, "prefix" if role == "prefix" else "device")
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
                        data = (json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n").encode()
                        if self.role == "prefix" and file.tell() + len(data) > PREFIX_BYTES:
                            raise OSError("prefix limit")
                        file.write(data)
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


def _prefix_core(mod, watch):
    _core(mod, watch)

    def attach(e, start, _, result, core, *args, **kwargs):
        if e.role != "core" or e.recorder is None or e.prefix is not None:
            raise ValueError("unexpected core")
        e.prefix = _Prefix(os.environ["STEP_RECORD_EVENTS_DIR"], e.dp, os.environ["STEP_RECORD_DEVICE"])
        e.prefix.attach(e, core.scheduler, mod, sys.modules["vllm.v1.core.kv_cache_utils"])

    # After construction of the scheduler and pool, before EngineCoreProc starts input threads.
    watch(mod.EngineCore, "__init__", after=attach)


def _ids(blocks):
    if len(blocks) > MAX_BLOCKS:
        raise ValueError("block limit")
    return [b.block_id for b in blocks]


def _groups(groups):
    if len(groups) > 64 or sum(map(len, groups)) > MAX_BLOCKS:
        raise ValueError("group limit")
    return [_ids(group) for group in groups]


def _edges(q):
    return (q.num_free_blocks, q.fake_free_list_head.next_free_block.block_id,
            q.fake_free_list_tail.prev_free_block.block_id, q._cached_head.block_id if q._cached_head else None)


class _PrefixQueue(queue.Queue):
    """Bound variable-length vectors as well as row count, under the queue's own mutex."""

    values = 0

    def _put(self, row):
        count = row.pop("_values", 0)
        if self.values + count > MAX_QUEUED_VALUES:
            raise queue.Full
        self.values += count
        super()._put((row, count))

    def _get(self):
        row, count = super()._get()
        self.values -= count
        return row


class _Prefix(Recorder):
    """One scheduler's operations in call order. Intake runs separately, keyed by primary receive."""

    queue_type = _PrefixQueue

    def __init__(self, directory, rank, revision):
        super().__init__(directory, "prefix", rank, 8, revision)
        self.patches = []
        self.secret = os.urandom(32)
        self.local = threading.local()
        self.owner = threading.get_ident()
        self.buffer = []
        self.values = self.total = 0
        self.active = False
        self.receipts = self.preparations = 0

    def op(self, name, *fields):
        if threading.get_ident() != self.owner:
            raise ValueError("cache thread")
        for field in fields:
            if isinstance(field, list) and field:
                self.values += sum(map(len, field)) if isinstance(field[0], list) else len(field)
        self.buffer.append((name, *fields))
        self.total += 1
        if len(self.buffer) >= 256 or self.values >= 8192:
            self.flush()

    def flush(self):
        if self.buffer:
            rows, self.buffer = self.buffer, []
            self.write("ops", first=self.total - len(rows) + 1, rows=rows, _values=self.values)
            self.values = 0

    def tag(self, domain, value):
        import hashlib
        return hashlib.blake2b(value, key=self.secret, person=domain, digest_size=16).hexdigest()

    def key(self, packed):
        return (self.tag(b"key", self.utils.get_block_hash(packed)), self.utils.get_group_id(packed))

    def receiving(self, seq):
        self.receipts += 1
        self.local.receive = seq
        self.local.front = None
        self.local.extras = None

    def frontend(self, result, request, prefix_hash_config):
        supplied = request.block_hashes
        self.local.front = (None if supplied is None else len(supplied), result is not None)

    def hashing(self, request):
        self.local.extras = []
        self.local.base = len(request.block_hashes)

    def hashed(self, result, hash_function, parent_block_hash, curr_block_token_ids, extra_keys=None):
        import marshal
        extras = self.local.extras
        if len(extras) >= MAX_BLOCKS:
            raise ValueError("key limit")
        extras.append(None if extra_keys is None else self.tag(b"extra", marshal.dumps(extra_keys, 2)))

    def updated(self, result, request):
        start = self.local.base
        hashes = request.block_hashes
        if len(hashes) - start != len(self.local.extras):
            raise ValueError("missing hash calls")
        if getattr(self.local, "receive", None) is None and len(hashes) != start:
            self.op("extend", self.live[request.request_id], start, request.num_tokens,
                    [self.tag(b"key", h) for h in hashes[start:]], self.local.extras)
            self.local.extras = []

    def identity(self, request):
        from array import array

        if request.prompt_embeds is not None or request.prompt_is_token_ids is not None or request.resumable:
            raise ValueError("unsupported input")
        n = request.num_tokens
        if n > 1048576 or n > self.grain * MAX_BLOCKS or len(request.block_hashes) > MAX_BLOCKS:
            raise ValueError("prefix limit")
        # The independent chain includes a short last slice even when it cannot be cached.
        previous = b""
        tokens = []
        for start in range(0, n, self.grain):
            chunk = array("i", request._all_token_ids[start:start + self.grain])
            tokens.append(self.tag(b"tokens", previous + chunk.tobytes()))
            previous = bytes.fromhex(tokens[-1])
        return tokens, [self.tag(b"key", h) for h in request.block_hashes]

    def prepared(self, receive, request):
        if self.dropped:
            return
        if receive != self.local.receive or self.local.front is None:
            raise ValueError("missing frontend")
        tokens, keys = self.identity(request)
        self.write("input", receive=receive, length=request.num_tokens, frontend=self.local.front,
                   tokens=tokens, keys=keys, local_start=self.local.base, extras=self.local.extras,
                   _values=len(tokens) + len(keys) + len(self.local.extras),
                   salt=self.tag(b"salt", request.cache_salt.encode()) if request.cache_salt else None,
                   adapter=request.lora_request is not None, multimodal=bool(request.mm_features))
        self.local.receive = None
        self.local.extras = []
        self.preparations += 1

    def patch(self, target, name, replacement):
        original = vars(target).get(name)
        setattr(target, name, replacement)
        self.patches.append((target, name, original, replacement))

    def watch(self, target, name, before=None, after=None):
        # Instance hooks keep methods already wrapped by the primary and device observers.
        descriptor = vars(target).get(name)
        is_class = isinstance(descriptor, classmethod)
        original = descriptor.__func__ if is_class else getattr(target, name)

        @wraps(original)
        def wrapped(*args, **kwargs):
            if not self.active or self.pid != os.getpid() or self.dropped:
                return original(*args, **kwargs)
            if before:
                try:
                    before(*args, **kwargs)
                except Exception as exc:
                    self.lost(type(exc).__name__)
            try:
                result = original(*args, **kwargs)
            except BaseException:
                self.lost("interrupted")
                raise
            if after:
                try:
                    after(result, *args, **kwargs)
                except Exception as exc:
                    self.lost(type(exc).__name__)
            return result

        self.patch(target, name, classmethod(wrapped) if is_class else wrapped)

    def attach(self, events, scheduler, engine, utils):
        self.live, self.utils = events.live, utils
        kv = scheduler.kv_cache_manager
        coord = kv.coordinator
        pool = self.pool = kv.block_pool
        self.grain = pool.hash_block_size
        q = pool.free_block_queue
        if (scheduler.requests or scheduler.connector is not None or len(coord.single_type_managers) > 64
                or any(m.block_pool is not pool or m.req_to_blocks for m in coord.single_type_managers)
                or pool.null_block.block_id != 0 or not pool.null_block.is_null or pool.cached_block_hash_to_block
                or pool.cached_block_hashes_by_block or pool._unmaterialized_block_ids or pool._reuse_watchers
                or q._cached_head is not None or q.num_free_blocks != pool.num_gpu_blocks - 1):
            raise ValueError("unsupported initial state")
        previous = q.fake_free_list_head
        for i, block in enumerate(pool.blocks):
            if block.block_id != i or block.ref_cnt or block.block_hash is not None:
                raise ValueError("nonempty pool")
            if i:
                if block.is_null or previous.next_free_block is not block or block.prev_free_block is not previous:
                    raise ValueError("initial order")
                previous = block
        if previous.next_free_block is not q.fake_free_list_tail or q.fake_free_list_tail.prev_free_block is not previous:
            raise ValueError("initial tail")

        self.watch(engine, "frontend_block_hashes", after=self.frontend)
        self.watch(utils, "hash_block_tokens", after=self.hashed)
        self.watch(engine.Request, "update_block_hashes", self.hashing, self.updated)
        self.watch(engine.Request, "truncate_block_hashes", after=lambda _, request, *a, **k:
                   self.op("truncate", self.live[request.request_id], len(request.block_hashes), request.num_tokens))
        self.watch(engine.Request, "get_max_cache_hit_length", after=lambda value, request, bound=None:
                   self.op("limit", self.live[request.request_id], request.num_tokens, request.prefix_cache_hit_limit,
                           bound, value))
        self.decisions(scheduler, kv, coord)
        self.transitions(pool, q)
        self.write("initial", blocks=pool.num_gpu_blocks, queue=_edges(q), grain=self.grain, limit=PREFIX_BYTES,
                   lookahead=pool.num_hash_lookahead_tokens, enabled=kv.enable_caching, watermark=kv.watermark_blocks,
                   max_length=kv.max_model_len, scheduler_block=coord.scheduler_block_size,
                   retention=coord.retention_interval, partial=coord.enable_partial_hash_hits,
                   lookup_groups=[list(ids) for config, size, ids in coord.attention_groups],
                   groups=[[m.kv_cache_group_id, type(m).__name__, m.block_size, m.cache_hit_alignment_tokens,
                            m.enable_caching, m.max_admission_blocks_per_request, m.retains_longer_hit,
                            getattr(m, "num_retained_tokens", None), getattr(m, "same_step_hits", None)]
                           for m in coord.single_type_managers],
                   replay=scheduler.prefix_replay_tokens, replay_groups=scheduler.prefix_replay_group_ids,
                   budget=scheduler.max_num_scheduled_tokens, capacity=scheduler.max_num_active_reqs,
                   slots=scheduler.max_num_running_reqs, deferred=scheduler.defer_block_free)
        self.active = True

    def decisions(self, scheduler, kv, coord):
        def probe(request, max_cache_hit_length=None):
            sp = request.sampling_params
            params = sp or request.pooling_params
            self.op("probe", self.live[request.request_id], request.num_tokens, len(request.block_hashes),
                    request.prefix_cache_hit_limit, max_cache_hit_length,
                    bool(params and params.skip_reading_prefix_cache),
                    bool(sp and (sp.prompt_logprobs is not None or sp.prompt_logprob_token_ids is not None)))
            if request.num_preemptions or request.num_tokens != request.num_prompt_tokens:
                self.op("resumed", *self.identity(request))

        def group(cls, block_hashes, max_length, kv_cache_group_ids, block_pool, block_size, manager_config,
                  alignment_tokens, dcp_world_size=1, num_request_tokens=None):
            self.op("group", list(kv_cache_group_ids), max_length, block_size, alignment_tokens,
                    dcp_world_size, num_request_tokens)

        def allocate(request, num_new_tokens, num_new_computed_tokens=0, new_computed_blocks=None,
                     num_lookahead_tokens=0, num_external_computed_tokens=0, delay_cache_blocks=False,
                     num_encoder_tokens=0, full_sequence_must_fit=False, reserved_blocks=0,
                     has_scheduled_reqs=True, skip_zeroing_group_ids=()):
            self.op("allocate", self.live[request.request_id], request.status.name, request.num_computed_tokens,
                    request.num_in_flight_tokens, num_new_tokens, num_new_computed_tokens, num_external_computed_tokens,
                    num_lookahead_tokens, num_encoder_tokens, delay_cache_blocks, full_sequence_must_fit,
                    reserved_blocks, has_scheduled_reqs, self.pool.free_block_queue.num_free_blocks,
                    _groups(new_computed_blocks.blocks) if new_computed_blocks is not None else None)

        def need(result, request_id, num_tokens, new_computed_blocks, num_encoder_tokens, total_computed_tokens,
                 num_local_computed_tokens, num_tokens_main_model, apply_admission_cap=False, **kwargs):
            self.op("need", self.live[request_id], apply_admission_cap, num_tokens, total_computed_tokens,
                    num_tokens_main_model, result, self.pool.free_block_queue.num_free_blocks)

        self.watch(scheduler, "schedule", lambda *a, **k: self.op("schedule", scheduler.current_step))
        self.watch(scheduler, "_get_local_prefix_cache_hit", probe,
                   lambda hit, *a, **k: self.op("hit", *hit[1:]))
        self.watch(scheduler, "_mark_prefix_replay", after=lambda width, request, num_hit_tokens, window_loaded:
                   self.op("replay", self.live[request.request_id], num_hit_tokens, window_loaded, width,
                           request.replay_start))
        self.watch(scheduler, "_preempt_request", lambda request, timestamp, drop_stale_output=False:
                   self.op("preempt", self.live[request.request_id], request.num_computed_tokens, drop_stale_output))
        self.watch(scheduler, "_free_request_blocks", lambda request:
                   self.op("release", self.live[request.request_id], request.status.name, request.num_computed_tokens,
                           request.num_in_flight_tokens, request.last_sched_seq, scheduler.processed_step_seq))
        self.watch(scheduler, "finish_requests", lambda request_ids, finished_status:
                   self.op("finish", finished_status.name, request_ids is None))
        self.watch(kv, "get_computed_blocks", lambda request, max_cache_hit_length=None:
                   self.op("lookup", self.live[request.request_id], max_cache_hit_length),
                   lambda hit, *a, **k: self.op("local", hit[1], hit[2], _groups(hit[0].blocks)))
        for name in ("get_num_cached_tokens", "get_num_cached_tokens_per_group", "extend_cached_prefix"):
            self.watch(kv, name, lambda request, num_tokens=None, method=name:
                       self.op("estimate", method, self.live[request.request_id], num_tokens),
                       lambda result, *a, **k: self.op("estimated", result))
        self.watch(coord, "find_longest_cache_hit", lambda block_hashes, max_cache_hit_length, num_request_tokens=None:
                   self.op("bound", max_cache_hit_length, num_request_tokens),
                   lambda result, *a, **k: self.op("combined", result[1], result[2], _groups(result[0])))
        owners = {next(c for c in config.manager_cls.__mro__ if "find_longest_cache_hit" in vars(c))
                  for config, size, ids in coord.attention_groups}
        for cls in owners:
            self.watch(cls, "find_longest_cache_hit", group, lambda result, *a, **k:
                       self.op("matched", result[1], _groups(result[0])))
        self.watch(kv, "allocate_slots", allocate, lambda result, *a, **k:
                   self.op("allocated", None if result is None else _groups(result.blocks),
                           self.pool.free_block_queue.num_free_blocks))
        self.watch(coord, "get_num_blocks_to_allocate", after=need)
        self.watch(coord, "has_unmaterialized_hit", after=lambda result, *a, **k: self.op("pending", result))
        self.watch(kv, "defers_hit", after=lambda result, *a, **k: self.op("defer", result))
        self.watch(kv, "cache_blocks", lambda request, num_computed_tokens:
                   self.op("commit", self.live[request.request_id], num_computed_tokens, request.num_computed_tokens,
                           request.num_in_flight_tokens))
        self.watch(coord, "cache_blocks", lambda request, num_computed_tokens:
                   self.op("publish", self.live[request.request_id], num_computed_tokens, request.num_tokens))
        self.watch(coord, "get_num_cacheable_tokens", after=lambda result, num_computed_tokens:
                   self.op("eligible", num_computed_tokens, result))
        self.watch(coord, "evict_uncomputed_blocks", lambda request_id, num_computed_tokens:
                   self.op("rollback", self.live[request_id], num_computed_tokens))
        for m in coord.single_type_managers:
            self.watch(m, "_apply_cow", lambda request_id, block_idx, source_block, cow_block, g=m.kv_cache_group_id:
                       self.op("copy", self.live[request_id], g, block_idx, source_block.block_id, cow_block.block_id))
            self.watch(m, "pop_blocks_for_free", after=lambda blocks, request_id, g=m.kv_cache_group_id:
                       self.op("detach", self.live[request_id], g, _ids(blocks)))

    def transitions(self, pool, q):
        index = pool.cached_block_hash_to_block

        def found(block, key):
            self.op("find", *self.key(key), block.block_id if block is not None else None,
                    block.ref_cnt if block is not None else None,
                    block.block_id in pool._unmaterialized_block_ids if block is not None else None)

        def full(request, blocks, num_cached_blocks, num_full_blocks, block_size, kv_cache_group_id,
                 block_mask=None, materialized=False):
            if num_cached_blocks < num_full_blocks:
                self.op("full", self.live[request.request_id], kv_cache_group_id, block_size, num_cached_blocks,
                        num_full_blocks, _ids(blocks[num_cached_blocks:num_full_blocks]),
                        list(block_mask) if block_mask is not None else None, materialized)

        def partial(request, block, num_tokens, kv_cache_group_id, block_size):
            self.op("partial", self.live[request.request_id], kv_cache_group_id, block_size, num_tokens, block.block_id)

        def queue_change(method, blocks):
            if blocks:
                self.op(method, _ids(blocks), _edges(q))

        # Capture the actual stores, including a CoW pin outside BlockPool and lazy reversed frees.
        cls = type(pool.null_block)
        store = cls.__setattr__

        def assign(block, name, value):
            if name == "ref_cnt" and self.active and not self.dropped and self.pid == os.getpid():
                try:
                    if getattr(block, "pool", None) is pool._weak_self:
                        self.op("ref", block.block_id, block.ref_cnt, value)
                except Exception as exc:
                    self.lost(type(exc).__name__)
            store(block, name, value)

        self.patch(cls, "__setattr__", assign)
        self.watch(index, "get_one_block", after=found)
        self.watch(index, "insert", after=lambda _, key, block:
                   self.op("insert", *self.key(key), block.block_id, index._cache[key]))
        self.watch(index, "pop", after=lambda result, key, block_id:
                   self.op("pop", *self.key(key), block_id, result is not None, index._cache.get(key)))
        self.watch(pool, "get_cached_block", lambda block_hash, kv_cache_group_ids:
                   self.op("ask", self.tag(b"key", block_hash), list(kv_cache_group_ids)))
        self.watch(pool, "new_step_starts", after=lambda _: self.op("materialize"))
        self.watch(pool, "cache_full_blocks", full)
        self.watch(pool, "cache_partial_block", partial, lambda result, request, block, *a, **k:
                   self.op("partial_end", self.key(result) if result is not None else None,
                           block.block_id in pool._unmaterialized_block_ids))
        self.watch(pool, "_insert_block_hash", lambda block_hash_with_group_id, block, num_tokens:
                   self.op("register", *self.key(block_hash_with_group_id), block.block_id, num_tokens))
        self.watch(pool, "_remove_cached_block_hashes", lambda block: self.op("clear", block.block_id),
                   lambda removed, block: self.op("cleared", block.block_id, len(removed)))
        self.watch(pool, "move_block_hashes", lambda src_block, dst_block:
                   self.op("move", src_block.block_id, dst_block.block_id))
        self.watch(pool, "_maybe_evict_cached_block", after=lambda evicted, block:
                   self.op("evict", block.block_id, evicted))
        self.watch(pool, "evict_blocks", lambda block_ids: self.op("explicit", len(block_ids)))
        self.watch(pool, "reset_prefix_cache", after=lambda result: self.op("reset", result, _edges(q)))
        self.watch(pool, "get_new_blocks", lambda num_blocks: self.op("take", num_blocks),
                   lambda blocks, num_blocks: self.op("assigned", _ids(blocks)))
        self.watch(pool, "touch", lambda blocks: self.op("touch", _ids(blocks)))
        for name in ("free_blocks", "unpin_blocks", "deprioritize_blocks"):
            self.watch(pool, name, lambda *a, method=name, **k: self.op(method),
                       lambda _, *a, **k: self.op("released", _edges(q)))
        self.watch(q, "popleft", after=lambda block: queue_change("left", [block]))
        self.watch(q, "popleft_n", after=lambda blocks, n: queue_change("left", blocks))
        for name in ("remove", "append"):
            self.watch(q, name, after=lambda _, block, method=name: queue_change(method, [block]))
        for name in ("prepend_n", "append_n", "insert_before_cached"):
            self.watch(q, name, after=lambda _, blocks, method=name: queue_change(method, blocks))

    def finish(self, reason, events):
        if not self.active or reason != "drained" or self.receipts != self.preparations:
            self.lost("incomplete prefix")
        self.active = False
        for target, name, original, replacement in reversed(self.patches):
            if vars(target).get(name) is replacement:
                if original is None:
                    delattr(target, name)
                else:
                    setattr(target, name, original)
        self.patches.clear()
        self.secret = None
        self.flush()
        if hasattr(self, "pool"):
            pool = self.pool
            index = pool.cached_block_hash_to_block
            self.write("final", queue=_edges(pool.free_block_queue), keys=len(index), duplicates=len(index._dup_ids),
                       pending=len(pool._unmaterialized_block_ids), refs=sum(b.ref_cnt for b in pool.blocks))
        self.write("close", reason=reason, operations=self.total, receives=self.receipts, inputs=self.preparations,
                   primary_seq=events.seq, primary_dropped=events.dropped)
        self.writer.join(timeout=2)
        if self.writer.is_alive() or self.dropped:
            events.recorder.lost("prefix")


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


def install(hook, *, prefix=False):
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
    if prefix:
        patches["vllm.v1.engine.core"] = _prefix_core
    for name, patch in patches.items():
        def apply(mod, previous=hook.PATCHES.get(name), extra=patch):
            if previous:
                previous(mod)
            extra(mod, hook._watch)

        hook.PATCHES[name] = apply
