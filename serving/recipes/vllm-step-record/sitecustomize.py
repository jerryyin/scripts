"""vLLM's per-step record for a served hour: one line per engine step with its wall-clock start and end, its GPU
time and its prompt and decode work, and one line per prefill-delayer or prefill-hold decision change, printed by the
engine's own processes. The toolkit's vLLM recipes put this directory first on the engine's PYTHONPATH with VLLM_STEP_RECORD=1
(serving/recipes/deepseek-v4.1-flash/vllm-dspark5-common.sh, RECIPE_STEP_RECORD=on), together with vLLM's
--enable-logging-iteration-details; read by tokenspeed/serving/batch_log.py vllm-steps.

Why a hook: --enable-logging-iteration-details makes the output worker time every iteration with two GPU events
(vllm/v1/worker/iteration_timing.py) and ships the records to the frontend in SchedulerStats.iteration_records; the
Rust frontend the recipes serve (VLLM_USE_RUST_FRONTEND=1, vllm-rs) drops them on the deepseek-v41-flash-8a13616 image
(only its 10 s stats lines, src/llm/src/log_stats.rs) and prints one "Iteration(k)" line per step on the
nightly-124544149 image (src/engine-core-client/src/metrics.rs:132), without a wall-clock time. This hook prints them
where they are made, on every image, and adds what the records lack: a wall-clock time for each step (from one GPU
anchor event per worker) and the delayer's or the hold's decisions. It needs the flag: vLLM makes the IterationTimer
it reads only when gpu_iteration_timing holds (vllm/config/vllm.py), which needs --enable-logging-iteration-details.

Optional on nightly-124544149, TP1/PP1 DEP8: also export STEP_RECORD_EVENTS_DIR as a fresh absolute directory
before starting the engine. Buffered JSONL per process, separate from stdout. Every event has v, role, pid, dp,
seq, phase, wall_ns, mono_ns and cumulative dropped. Require open through close, consecutive seq from 1 and zero
drops. Join core schedule.seq = send.b = result.b, then send.rpc = worker dispatch.rpc = timer.rpc (execute_model or
execute_dummy_batch message ID on this DP rank). Join timer.i to device.i and vllm-step i. With the local executor
there is no send and timer.b is the schedule seq. Worker-only b is its dispatch seq.
A request key is its add seq. Schedule rows are [key, context before advance, scheduled, prefill, speculative slots,
output placeholders]. Result rows are [key, drafted, verified, sampled before stop, after stop, emitted or null,
finish reason, [local cache, external cache, computed] or null]. Null is unavailable, never credit it as delivery.
Clock spans are host monotonic ns. Only device.start_ns/end_ns are anchored GPU wall estimates. Capture throughout
warmup and drain and intersect with client windows offline. A missing device event can be an unread final timing.

With both options above, STEP_RECORD_DEVICE=<40 lowercase hex toolkit revision> opts into the separate admission
and device streams described in README.md. In this mode the first anchor is asynchronous, sync_us is its host
uncertainty interval, and the core closes at the end of request processing before resource teardown.
STEP_RECORD_PREFIX=1 additionally journals local prefix operations in that mode only (see README.md).

Lines (STEP_LINE and DELAYER_LINE below; one write per batch of lines, at most every FLUSH_S seconds):
  vllm-step dp=D i=I start=S end=E gpu_ms=G ctx_reqs=A ctx_tokens=B gen_reqs=C gen_tokens=T dummy=0|1 read=R
    D the data-parallel rank, I the worker timer's iteration index (real and dummy steps; a gap is a dropped timing),
    S and E the step's GPU start and end in Unix seconds (anchor wall time + the anchor event's elapsed time to the
    step's start event; E = S + G/1000; the anchor moves to a read step's start event once it is REANCHOR_MS old, since
    an event interval is a float32 of milliseconds, 0.25 ms coarse after an hour), G vLLM's own elapsed_ms (start event before execute_model, end event after
    sample_tokens), A..T vLLM's IterationDetails (context = requests with prompt tokens this step), R the host time
    the record was read (after its end event completed; R - E is the reporting lag, which bounds clock drift).
  vllm-step-anchor dp=D wall=W sync_us=U pid=P
    the anchor: W the estimated Unix time of the anchor event, taken between two device synchronizations U
    microseconds apart in legacy mode, or from the wider host bracket described above in device mode.
  vllm-delayer dp=D t=T step=K reason=R fire=0|1 prev=Q run=N prefillable=P pending=X decodes=Y queue_hot=H partial=Z
    each decision of vLLM's PrefillDelayer (vllm/v1/core/sched/prefill_delayer.py decide) whose reason differs from
    the previous one, and every FIRE with prefillable ranks (a release); K counts this engine's decisions, N is how
    many consecutive decisions had reason Q, P..Z the DP-summed state the decision read. (The prefill delayer, vLLM
    #65655, is in the deepseek-v41-flash-8a13616 image; vLLM main's images have the hold below instead.)
  vllm-hold dp=D t=T step=K reason=R hold=0|1 prev=Q run=N held_s=H work=W x=X x_max=M queued=U decodes=Y t_dec_ms=TD
            f_ms=F a_ms_ktok=A b_ms_ktok=B
    each decision of vLLM's cross-DP prefill hold (vllm/v1/core/sched/dp_prefill_hold.py PrefillHoldPolicy.update,
    vLLM #66927, --enable-prefill-hold; e.g. the nightly-124544149 image) whose reason differs from the previous one:
    R wait or idle holds every rank's prefill, any other reason (cost, deadline, cold, no_decode, no_local_decode,
    blocked, nothing, invalid) releases; K counts this policy's decisions, N how many consecutive ones had reason Q,
    H how long the hold had lasted before this decision (s; -1 when none), W the ranks with prefill to run, X and M the
    prefill tokens all ranks and the busiest rank would run if released, U the requests with prefill that could run,
    Y the running decodes (DP sums of the ranks' rows), TD the policy's pure-decode step estimate and F, A, B its fitted
    mixed-step overhead (F + A * M/1000 + B * X/1000 ms). Every rank runs the same policy on the same rows, so only
    DP rank 0 (the policy's log_stats rank) prints.

Cost per step: the worker reads one more event interval (both events complete) and formats one line; a line batch is
one os.write. The anchor costs two torch.cuda.synchronize() calls once per worker, at its first timed step. Lines are
kept in memory between writes (at most MAX_BUFFER lines). Nothing changes what vLLM schedules or computes.
Refused (ImportError at the engine's start) when VLLM_STEP_RECORD=1 and the served vLLM lacks what it patches.
"""
import os
import sys
import time

STEP_LINE = ("vllm-step dp={dp} i={i} start={start:.6f} end={end:.6f} gpu_ms={gpu_ms:.3f} ctx_reqs={ctx_reqs} "
             "ctx_tokens={ctx_tokens} gen_reqs={gen_reqs} gen_tokens={gen_tokens} dummy={dummy} read={read:.6f}")
ANCHOR_LINE = "vllm-step-anchor dp={dp} wall={wall:.6f} sync_us={sync_us:.0f} pid={pid}"
DELAYER_LINE = ("vllm-delayer dp={dp} t={t:.6f} step={step} reason={reason} fire={fire} prev={prev} run={run} "
                "prefillable={prefillable} pending={pending} decodes={decodes} queue_hot={queue_hot} partial={partial}")
HOLD_LINE = ("vllm-hold dp={dp} t={t:.6f} step={step} reason={reason} hold={hold} prev={prev} run={run} "
             "held_s={held_s:.6f} work={work:.0f} x={x:.0f} x_max={x_max:.0f} queued={queued:.0f} decodes={decodes:.0f} "
             "t_dec_ms={t_dec_ms:.3f} f_ms={f_ms:.3f} a_ms_ktok={a_ms_ktok:.3f} b_ms_ktok={b_ms_ktok:.3f}")
FLUSH_S = 1.0
REANCHOR_MS = 30000.0
MAX_BUFFER = 4096
# What the hook patches, by module (checked when the module is imported; a missing name refuses the start).
TARGETS = {
    "vllm.v1.worker.iteration_timing": ("IterationTimer", "_TimedIteration"),
    "vllm.v1.core.sched.prefill_delayer": ("PrefillDelayer",),
    "vllm.v1.core.sched.dp_prefill_hold": ("PrefillHoldPolicy",),
}


class _Out:
    """Lines to file descriptor 1, written a batch at a time."""

    def __init__(self, fd=1, clock=time.monotonic):
        self.fd, self.clock, self.lines, self.last = fd, clock, [], clock()

    def put(self, line):
        self.lines.append(line)
        if len(self.lines) >= MAX_BUFFER or self.clock() - self.last >= FLUSH_S:
            self.flush()

    def flush(self):
        if self.lines:
            data = ("\n".join(self.lines) + "\n").encode()
            self.lines = []
            while data:
                data = data[os.write(self.fd, data):]
        self.last = self.clock()


OUT = _Out()


def _dp_rank():
    try:
        from vllm.distributed.parallel_state import get_dp_group
        return get_dp_group().rank_in_group
    except Exception:  # noqa: BLE001 - a record without its rank is still a record
        return -1


def patch_iteration_timing(mod, torch=None, wall=time.time, dp_rank=_dp_rank):
    """Anchor each worker's GPU events to the wall clock and print each timed iteration as it is read."""
    for name in TARGETS[mod.__name__]:
        if not hasattr(mod, name):
            raise ImportError(f"VLLM_STEP_RECORD=1: {mod.__name__} has no {name}; this vLLM has no GPU iteration "
                              "timing (vllm/v1/worker/iteration_timing.py of vLLM main 647a76866 or later)")
    if torch is None:
        import torch
    state = {}
    start0 = mod.IterationTimer.start
    read0 = mod._TimedIteration.read

    def start(self, details, is_dummy=False):
        if DEVICE is not None:
            before = DEVICE.anchor() if not state else None
            result = start0(self, details, is_dummy)
            if before and details is not None and self._started and self._started[2] is not None:
                state.update(anchor=self._started[2], before=before, dp=dp_rank())
            return result
        if details is not None and "anchor" not in state:
            torch.cuda.synchronize()
            t0 = wall()
            anchor = torch.Event(enable_timing=True)
            anchor.record()
            torch.cuda.synchronize()
            t1 = wall()
            state.update(anchor=anchor, wall=(t0 + t1) / 2, dp=dp_rank())
            OUT.put(ANCHOR_LINE.format(dp=state["dp"], wall=state["wall"], sync_us=(t1 - t0) * 1e6, pid=os.getpid()))
        return start0(self, details, is_dummy)

    def publish(self, rec):
        if DEVICE is not None:
            if not state:
                return rec
            if "wall" not in state:
                after = DEVICE.anchor()
                before = state["before"]
                state["wall"] = (before[1] + after[1]) / 2e9
                OUT.put(ANCHOR_LINE.format(dp=state["dp"], wall=state["wall"],
                                           sync_us=(after[3] - before[0]) / 1e3, pid=os.getpid()))
                if EVENTS is not None:
                    EVENTS.detail("write", "clock", before=before, after=after)
        since = 0.0 if state["anchor"] is self.start else state["anchor"].elapsed_time(self.start)
        s = state["wall"] + since / 1000.0
        if since >= REANCHOR_MS:  # chain the anchor (see the header): this start event, at its wall time
            state["anchor"], state["wall"] = self.start, s
        OUT.put(STEP_LINE.format(dp=state["dp"], i=rec.iteration_index, start=s, end=s + rec.elapsed_ms / 1000.0,
                                 gpu_ms=rec.elapsed_ms, ctx_reqs=rec.num_ctx_requests, ctx_tokens=rec.num_ctx_tokens,
                                 gen_reqs=rec.num_generation_requests, gen_tokens=rec.num_generation_tokens,
                                 dummy=int(bool(rec.is_dummy)), read=wall()))
        if EVENTS is not None:
            EVENTS.observe(_Events.device, rec, s)
        return rec

    def read(self):
        rec = read0(self)
        if DEVICE is None:
            return publish(self, rec)
        try:
            return publish(self, rec)
        except Exception as exc:
            if EVENTS is not None:
                EVENTS.detail("lost", f"clock:{type(exc).__name__}")
            return rec

    mod.IterationTimer.start = start
    mod._TimedIteration.read = read


def patch_prefill_delayer(mod, wall=time.time, dp_rank=None):
    """Print each change of the delayer's decision and each release (a FIRE with prefillable ranks)."""
    if not hasattr(mod, "PrefillDelayer"):
        raise ImportError(f"VLLM_STEP_RECORD=1: {mod.__name__} has no PrefillDelayer")
    decide0 = mod.PrefillDelayer.decide

    def decide(self, st):
        fire, reason = decide0(self, st)
        k = getattr(self, "_srec_step", 0) + 1
        prev, run = getattr(self, "_srec_prev", None), getattr(self, "_srec_run", 0)
        if reason != prev or (fire and st.prefillable):
            if not hasattr(self, "_srec_dp"):
                self._srec_dp = dp_rank() if dp_rank else int(os.environ.get("VLLM_STEP_RECORD_DP", "-1"))
            OUT.put(DELAYER_LINE.format(dp=self._srec_dp, t=wall(), step=k, reason=reason, fire=int(fire), prev=prev,
                                        run=run, prefillable=st.prefillable, pending=st.pending_tokens,
                                        decodes=st.decodes, queue_hot=st.queue_hot, partial=st.partial))
            run = 0
        self._srec_step, self._srec_prev, self._srec_run = k, reason, run + 1
        return fire, reason

    mod.PrefillDelayer.decide = decide


def patch_prefill_hold(mod, wall=time.time):
    """Print each change of the cross-DP prefill hold's decision (DP rank 0's policy; every rank decides alike)."""
    if not hasattr(mod, "PrefillHoldPolicy"):
        raise ImportError(f"VLLM_STEP_RECORD=1: {mod.__name__} has no PrefillHoldPolicy")
    update0 = mod.PrefillHoldPolicy.update

    def update(self, rows):
        held = getattr(self, "_held", None)
        reason = update0(self, rows)
        if not getattr(self, "log_stats", False):
            return reason
        k = getattr(self, "_srec_step", 0) + 1
        prev, run = getattr(self, "_srec_prev", None), getattr(self, "_srec_run", 0)
        if reason != prev:
            try:
                cols = list(zip(*rows)) if rows else [()] * 7
                work, x, decodes, queued = (sum(cols[i]) for i in (3, 4, 5, 6))
                x_max = max(cols[4], default=0.0)
            except (TypeError, IndexError, ValueError):  # an invalid row set: the policy said so too
                work = x = x_max = queued = decodes = -1.0
            cost = getattr(self, "_cost", None)
            OUT.put(HOLD_LINE.format(dp=0, t=wall(), step=k, reason=reason, hold=int(bool(self.hold)), prev=prev,
                                     run=run, held_s=-1.0 if held is None else held, work=work, x=x, x_max=x_max,
                                     queued=queued, decodes=decodes,
                                     t_dec_ms=(getattr(self, "_t_dec", None) or 0.0) * 1e3,
                                     f_ms=getattr(cost, "f", -1.0), a_ms_ktok=getattr(cost, "a", -1.0),
                                     b_ms_ktok=getattr(cost, "b", -1.0)))
            run = 0
        self._srec_step, self._srec_prev, self._srec_run = k, reason, run + 1
        return reason

    mod.PrefillHoldPolicy.update = update


def patch_engine_core(mod):
    """Give each DP engine core's delayer its rank (DPEngineCoreProc.dp_rank)."""
    cls = getattr(mod, "DPEngineCoreProc", None)
    if cls is None:
        return
    init0 = cls.__init__

    def init(self, *a, **k):
        init0(self, *a, **k)
        if getattr(self, "prefill_delayer", None) is not None:
            self.prefill_delayer._srec_dp = getattr(self, "dp_rank", -1)

    cls.__init__ = init


PATCHES = {
    "vllm.v1.worker.iteration_timing": patch_iteration_timing,
    "vllm.v1.core.sched.prefill_delayer": patch_prefill_delayer,
    "vllm.v1.core.sched.dp_prefill_hold": patch_prefill_hold,
    "vllm.v1.engine.core": patch_engine_core,
}


EVENTS = DEVICE = None


class _Events:
    """One process's observer. Keep only IDs and counts across calls, never a batch, tensor or request."""

    def __init__(self, directory, dp, role="core"):
        import threading
        self.pid, self.dp, self.role = os.getpid(), dp, role
        self.recorder = self.prefix = None
        self.rpc = self.last_rpc = None
        self.reply = threading.local()
        self.lock = threading.Lock()
        self.seq = self.dropped = 0
        self.last = time.monotonic()
        self.live, self.intake, self.batches, self.ready = {}, {}, {}, {}
        self.pending, self.windows = set(), {}
        self.throttled = None
        self.missing_timers = 0
        self.active = self.last_batch = self.schedule_start = None
        if not os.path.isabs(directory):
            raise OSError("STEP_RECORD_EVENTS_DIR must be absolute")
        path = os.path.join(directory, f"events-{dp}-{self.pid}.jsonl")
        self.file = open(path, "xb", buffering=131072, opener=lambda p, flags: os.open(p, flags, 0o600))
        try:
            self.emit("open")
        except OSError:
            self.file.close()
            raise

    def emit(self, phase, **data):
        import json
        with self.lock:
            self.seq += 1
            row = dict(v=1, role=self.role, pid=self.pid, dp=self.dp, seq=self.seq, phase=phase,
                       mono_ns=time.monotonic_ns(), wall_ns=time.time_ns(), dropped=self.dropped, **data)
            self.file.write((json.dumps(row, separators=(",", ":")) + "\n").encode())
            if phase in ("open", "close") or time.monotonic() - self.last >= FLUSH_S:
                self.file.flush()
                self.last = time.monotonic()
            return self.seq

    def observe(self, fn, *args, **kwargs):
        try:
            return fn(self, *args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - a bad observation must never retry or fail an engine call
            with self.lock:
                self.dropped += 1
                if self.dropped == 1:
                    print(f"step observer lost data: {type(exc).__name__}", file=sys.stderr)

    def detail(self, method, *args, **kwargs):
        if self.recorder is not None:
            try:
                return getattr(self.recorder, method)(*args, **kwargs)
            except Exception as exc:
                self.recorder.lost(type(exc).__name__)

    def close(self, reason="exit"):
        global EVENTS
        if self.pid != os.getpid() or self.file.closed:
            return
        EVENTS = None
        if self.recorder is not None:
            if reason == "exit" or (self.role == "core" and reason != "drained"):
                self.dropped += 1
            self.observe(lambda e: OUT.flush())
            if self.prefix is not None:
                self.observe(lambda e: e.prefix.finish(reason, e))
            self.detail("close", reason, self)
        self.observe(_Events.emit, "close", pending=sorted(self.pending), live=len(self.live),
                     batches=len(self.batches), active=self.active is not None, ready=len(self.ready),
                     missing_timers=self.missing_timers, windows=len(self.windows), intake=len(self.intake))
        try:
            self.file.close()
        except OSError as exc:
            print(f"step observer close failed: {type(exc).__name__}", file=sys.stderr)

    def received(self, core, request):
        seq = self.emit("receive", rid=request.request_id, external=request.external_req_id, client=request.client_index)
        self.detail("arrival", seq, request)
        if self.prefix is not None:
            self.prefix.receiving(seq)
        return seq

    def prepared(self, start, seq, result, core, request):
        self.intake[id(result[0])] = seq
        if self.prefix is not None:
            self.prefix.prepared(seq, result[0])

    def added(self, start, _, result, scheduler, request):
        rid = request.request_id
        key = self.emit("add", rid=rid, receive=self.intake.pop(id(request), None), prompt=request.num_prompt_tokens,
                        client=request.client_index, previous=self.live.get(rid))
        if scheduler.requests.get(rid) is request:
            self.live[rid] = key
        self.detail("admitted", key, scheduler, request, start)

    def finished(self, start, _, requests, scheduler, request_ids, finished_status):
        seq = self.emit("finish", reason=finished_status.name,
                        rows=[[self.live.pop(r.request_id, None), r.request_id] for r in requests])
        if self.prefix is not None:
            self.prefix.op("finished", seq)

    def terminal(self, start, _, result, core, req_ids, client_index, finish_reason, error=None):
        self.emit("terminal", rids=req_ids, client=client_index, reason=finish_reason.name)

    def scheduling(self, scheduler, throttle_prefills=False):
        self.schedule_start = time.monotonic_ns()
        self.throttled = throttle_prefills
        self.detail("scheduling", scheduler, self.live)

    def schedule(self, scheduler, scheduler_output):
        so = scheduler_output
        new = {r.req_id for r in so.scheduled_new_reqs}
        members, rows = {}, []
        for rid, n in so.num_scheduled_tokens.items():
            req = scheduler.requests[rid]
            key = members[rid] = self.live[rid]
            rows.append([key, req.num_computed_tokens, n, rid in new or req.is_prefill_chunk,
                         len(so.scheduled_spec_decode_tokens.get(rid, ())), req.num_output_placeholders])
        admitted = []
        for row in so.scheduled_new_reqs:
            req = scheduler.requests[row.req_id]
            admitted.append([members[row.req_id], req.num_preemptions, req.replay_start, self.cache(req.prefill_stats)])
        b = self.emit("schedule", start_ns=self.schedule_start, throttle=self.throttled, rows=rows, admitted=admitted,
                      preempted=[self.live.get(r) for r in so.preempted_req_ids or ()])
        self.detail("scheduled", b, scheduler)
        if self.prefix is not None:
            self.observe(lambda e: e.prefix.op("plan", b))
        if members:
            self.batches[id(so)] = b, members

    @staticmethod
    def cache(stats):
        if stats is not None:
            return [stats.num_local_cached_tokens, stats.num_external_cached_tokens, stats.num_computed_tokens]
        return None

    def sampled(self, scheduler, scheduler_output, model_runner_output):
        # The stop check deletes the tail in place. Runner order can differ from scheduler order.
        out = model_runner_output
        if self.prefix is not None:
            self.observe(lambda e: e.prefix.op("retire", e.batches.get(id(scheduler_output), (None,))[0]))
        return self.ready.pop(id(out), None), [len(tokens) for tokens in out.sampled_token_ids]

    def result(self, start, snapshot, outputs, scheduler, scheduler_output, model_runner_output):
        end = time.monotonic_ns()
        ready, counts = snapshot
        out = model_runner_output
        b, members = self.batches.pop(id(scheduler_output)) if scheduler_output.num_scheduled_tokens else (None, {})
        indices = {rid: i for i, rid in enumerate(out.req_ids)}
        delivered = {item.request_id: item for group in outputs.values() for item in group.outputs}
        drafted = out.num_drafted_tokens_per_req
        verified = out.num_verified_tokens_per_req
        rows = []
        for rid, key in members.items():
            i = indices.get(rid)
            raw = counts[i] if i is not None and counts else None
            after = len(out.sampled_token_ids[i]) if raw is not None else None
            # A late sample is still work of its original batch. Never credit a replacement's response to it.
            item = delivered.pop(rid, None) if self.live.get(rid, key) == key else None
            stats = item.prefill_stats if item else None
            reason = item.finish_reason if item else None
            rows.append([key, drafted[i] if i is not None and drafted is not None else None,
                         verified[i] if i is not None and verified is not None else None, raw, after,
                         len(item.new_token_ids) if item else None, reason.name if reason is not None else None,
                         self.cache(stats)])
            if reason is not None and self.live.get(rid) == key:
                self.live.pop(rid)
        extra = [[self.live.get(rid), rid, len(item.new_token_ids),
                  item.finish_reason.name if item.finish_reason is not None else None]
                 for rid, item in delivered.items()]
        seq = self.emit("result", b=b, rows=rows, extra=extra, get_ns=ready, update_ns=start, updated_ns=end)
        if self.prefix is not None:
            self.prefix.op("result", seq, b)

    def sent(self, start, _, result, queue, obj, timeout=None):
        # MultiprocExecutor sends this exact tuple. Reading _next_rpc_id after return can race another call.
        if self.recorder and self.role == "worker" and isinstance(obj, tuple) and len(obj) == 3:
            rpc, status, _ = obj
            if isinstance(rpc, int) and hasattr(status, "name"):
                self.detail("write", "response", rpc=rpc, status=status.name, start_ns=start)
        if self.role != "core" or not isinstance(obj, tuple) or len(obj) != 5:
            return
        rpc, method, args, _, _ = obj
        if method not in ("execute_model", "sample_tokens", "execute_dummy_batch"):
            return
        if method == "execute_model":
            self.last_batch = self.batches.get(id(args[0]), (None,))[0]
        elif method == "execute_dummy_batch":
            self.last_batch = None
        self.emit("send", rpc=rpc, method=method, b=self.last_batch, start_ns=start, end_ns=time.monotonic_ns())
        self.last_rpc = rpc

    def receiving(self, proc, rpc_request):
        self.rpc = rpc_request[0]
        self.detail("receiving", rpc_request)

    def replying(self, proc, output, call_id=0):
        self.reply.rpc = call_id

    def dispatch(self, worker, scheduler_output=None):
        dummy = scheduler_output is None
        b = None if dummy else self.batches.get(id(scheduler_output), (None,))[0]
        seq = self.emit("dispatch", b=b, rpc=self.rpc, dummy=dummy,
                        tokens=0 if dummy else scheduler_output.total_num_scheduled_tokens,
                        requests=0 if dummy else len(scheduler_output.num_scheduled_tokens))
        self.last_batch = seq if dummy or self.role == "worker" else b
        self.active = dict(b=self.last_batch, rpc=self.rpc, dummy=dummy, reductions=[])
        self.detail("begin", seq, self.rpc, scheduler_output)

    def graph(self, start, _, result, cudagraph_manager, num_reqs, num_tokens, *args, **kwargs):
        if self.active is not None:
            self.detail("descriptor", "target", result, num_reqs, num_tokens)
            desc = result[0]
            self.active.update(graph=[desc.cg_mode.name, num_reqs, num_tokens, desc.num_reqs, desc.num_tokens],
                               graph_ns=[start, time.monotonic_ns()])

    def reduction(self, start, _, result, group, tensor):
        if self.active is not None:
            self.detail("agreement", tensor)
            self.active["reductions"].append([start, time.monotonic_ns()])

    def forward(self, collector):
        if self.active is not None:
            self.active["forward_ns"] = time.monotonic_ns()

    def submit(self, start, _, result, worker, scheduler_output):
        self.active["execute_ns"] = [start, time.monotonic_ns()]
        if not scheduler_output.total_num_scheduled_tokens:
            self.active = None

    def sample(self, worker, grammar_output):
        self.detail("sampling", self.rpc)
        self.active.update(sample_ns=time.monotonic_ns(), sample_rpc=self.rpc)

    def timing(self, start, previous, result, timer):
        # finish assigns the index even if the end event fails. Never infer it from call order.
        active, self.active = self.active, None
        index = timer._pending[-1].index if len(timer._pending) > previous else None
        if index is not None:
            self.pending.add(index)
        else:
            self.missing_timers += 1
        self.detail("index", index)
        self.emit("timer", i=index, finish_ns=start, **active)

    def device(self, rec, start):
        self.pending.discard(rec.iteration_index)
        self.emit("device", i=rec.iteration_index, start_ns=round(start * 1e9),
                  end_ns=round((start + rec.elapsed_ms / 1000) * 1e9))

    def output(self, start, _, result, runner):
        if self.role == "worker":
            self.emit("output", rpc=getattr(self.reply, "rpc", None), start_ns=start, end_ns=time.monotonic_ns())
            self.reply.rpc = None
        elif self.batches:
            self.ready[id(result)] = [start, time.monotonic_ns()]

    def waited(self, start, _, result, core, future):
        if result is not None:
            self.ready[id(result)] = [start, time.monotonic_ns()]

    def consensus(self, start, _, result, *args, **kwargs):
        self.emit("consensus", b=self.last_batch, rpc=self.last_rpc, start_ns=start, end_ns=time.monotonic_ns(),
                  running=result[0])

    def window(self, start, _, result, window, topology, prefill):
        if self.dp == 0:
            self.windows[id(result)] = self.active["b"] if self.active else None

    def experts(self, start, _, result, policy, stats, old_global_expert_indices=None):
        if self.dp != 0:
            return
        import base64

        def cpu_array(t):
            if t is None or t.device.type != "cpu":
                return None
            a = t.numpy()
            return [a.dtype.str, a.shape, base64.b64encode(a.tobytes()).decode()]

        self.emit("experts", b=self.windows.pop(id(stats), None), start_ns=start, end_ns=time.monotonic_ns(),
                  total=cpu_array(stats.global_expert_load_window),
                  prefill=cpu_array(getattr(stats, "prefill_expert_load_window", None)),
                  old=cpu_array(old_global_expert_indices), proposed=cpu_array(result))


def _watch(target, name, before=None, after=None):
    from functools import wraps
    original = getattr(target, name)

    @wraps(original)
    def wrapped(*args, **kwargs):
        events = EVENTS
        if events is None or events.pid != os.getpid():
            return original(*args, **kwargs)
        state = events.observe(before, *args, **kwargs) if before else None
        start = time.monotonic_ns()
        result = original(*args, **kwargs)
        if after:
            events.observe(after, start, state, result, *args, **kwargs)
        return result

    setattr(target, name, wrapped)


def _process_stream(cls, entry, role):
    from functools import wraps
    init, shutdown = getattr(cls, entry), cls.shutdown

    @wraps(init)
    def start(self, vllm_config, *args, **kwargs):
        global EVENTS
        result = init(self, vllm_config, *args, **kwargs)
        try:
            dp = self.dp_rank if role == "core" else vllm_config.parallel_config.data_parallel_rank
            EVENTS = _Events(os.environ["STEP_RECORD_EVENTS_DIR"], dp, role)
            atexit.register(EVENTS.close)
            if DEVICE is not None:
                EVENTS.observe(DEVICE.connect, self, vllm_config, _watch)
        except (OSError, ValueError) as exc:
            print(f"step observer unavailable: {type(exc).__name__}", file=sys.stderr)
        return result

    @wraps(shutdown)
    def stop(self):
        if DEVICE is not None and EVENTS is not None:
            EVENTS.close("shutdown")
        try:
            return shutdown(self)
        finally:
            if EVENTS is not None:
                EVENTS.close()

    setattr(cls, entry, start)
    cls.shutdown = stop


def _event_mp(mod):
    _process_stream(mod.WorkerProc, "__init__", "worker")
    _watch(mod.MessageQueue, "enqueue", after=_Events.sent)
    _watch(mod.WorkerProc, "_execute_worker_rpc", _Events.receiving)
    _watch(mod.WorkerProc, "enqueue_output", _Events.replying)


def _event_core(mod):
    patch_engine_core(mod)
    _process_stream(mod.DPEngineCoreProc, "_init_data_parallel", "core")
    _watch(mod.EngineCore, "_wait_for_output", after=_Events.waited)
    _watch(mod.EngineCore, "preprocess_add_request", _Events.received, _Events.prepared)
    _watch(mod.EngineCoreProc, "_send_finish_outputs_to_client", after=_Events.terminal)


def _event_scheduler(mod):
    cls = mod.Scheduler
    _watch(cls, "add_request", after=_Events.added)
    _watch(cls, "finish_requests", after=_Events.finished)
    _watch(cls, "schedule", _Events.scheduling)
    _watch(cls, "_update_after_schedule", _Events.schedule)
    _watch(cls, "update_from_output", _Events.sampled, _Events.result)


def _event_worker(mod):
    _watch(mod.Worker, "execute_model", _Events.dispatch, _Events.submit)
    _watch(mod.Worker, "execute_dummy_batch", _Events.dispatch)
    _watch(mod.Worker, "sample_tokens", _Events.sample)


def _event_async(mod):
    _watch(mod.AsyncOutput, "get_output", after=_Events.output)
    _watch(mod.StepTimingCollector, "forward_start", _Events.forward)


def _event_timer(mod):
    patch_iteration_timing(mod)
    _watch(mod.IterationTimer, "finish", lambda e, timer: len(timer._pending), _Events.timing)


def _event_patches():
    return {
        "vllm.v1.engine.core": _event_core,
        "vllm.v1.executor.multiproc_executor": _event_mp,
        "vllm.v1.core.sched.scheduler": _event_scheduler,
        "vllm.v1.worker.gpu_worker": _event_worker,
        "vllm.v1.worker.iteration_timing": _event_timer,
        "vllm.v1.worker.gpu.model_runner": lambda m: _watch(m, "dispatch_cg_and_sync_dp", after=_Events.graph),
        "vllm.v1.worker.gpu.async_utils": _event_async,
        "vllm.distributed.parallel_state": lambda m: _watch(m.GroupCoordinator, "cpu_all_reduce_",
                                                          after=_Events.reduction),
        "vllm.config.parallel": lambda m: _watch(m.ParallelConfig, "sync_dp_state", after=_Events.consensus),
        "vllm.distributed.eplb.eplb_state": lambda m: _watch(m, "_planning_stats", after=_Events.window),
        "vllm.distributed.eplb.policy.lpt_2d": lambda m: _watch(m.Lpt2dEplbPolicy, "rebalance_experts",
                                                              after=_Events.experts),
        "vllm.distributed.eplb.policy_process": lambda m: _watch(m.EplbPolicyProcess, "rebalance_experts",
                                                               after=_Events.experts),
    }


class _Finder:
    """Runs PATCHES[name] right after module `name` executes."""

    def find_spec(self, name, path=None, target=None):
        if name not in PATCHES:
            return None
        import importlib.util
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(name)
        finally:
            sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            return spec
        exec0 = spec.loader.exec_module

        def exec_module(module):
            exec0(module)
            PATCHES[name](module)

        spec.loader.exec_module = exec_module
        return spec


def _chain():
    """Run the next sitecustomize on sys.path (the image's own), which this file shadows."""
    import importlib.machinery
    here = os.path.dirname(os.path.abspath(__file__))
    rest = [p for p in sys.path if os.path.abspath(p or ".") != here]
    spec = importlib.machinery.PathFinder.find_spec("sitecustomize", rest)
    if spec is not None and spec.origin and os.path.abspath(spec.origin) != os.path.abspath(__file__):
        import importlib.util
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)


_chain()
if os.environ.get("VLLM_STEP_RECORD") == "1":
    import atexit
    if os.environ.get("STEP_RECORD_EVENTS_DIR"):
        PATCHES.update(_event_patches())
        if os.environ.get("STEP_RECORD_DEVICE"):
            import re
            if re.fullmatch("[0-9a-f]{40}", os.environ["STEP_RECORD_DEVICE"]):
                import step_device as DEVICE
                DEVICE.install(sys.modules[__name__], prefix=os.environ.get("STEP_RECORD_PREFIX") == "1")
            else:
                print("step device observer refused: expected full toolkit revision", file=sys.stderr)
    sys.meta_path.insert(0, _Finder())
    atexit.register(OUT.flush)
