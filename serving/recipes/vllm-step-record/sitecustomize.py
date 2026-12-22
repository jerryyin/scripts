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

Lines (STEP_LINE and DELAYER_LINE below; one write per batch of lines, at most every FLUSH_S seconds):
  vllm-step dp=D i=I start=S end=E gpu_ms=G ctx_reqs=A ctx_tokens=B gen_reqs=C gen_tokens=T dummy=0|1 read=R
    D the data-parallel rank, I the worker timer's iteration index (real and dummy steps; a gap is a dropped timing),
    S and E the step's GPU start and end in Unix seconds (anchor wall time + the anchor event's elapsed time to the
    step's start event; E = S + G/1000; the anchor moves to a read step's start event once it is REANCHOR_MS old, since
    an event interval is a float32 of milliseconds, 0.25 ms coarse after an hour), G vLLM's own elapsed_ms (start event before execute_model, end event after
    sample_tokens), A..T vLLM's IterationDetails (context = requests with prompt tokens this step), R the host time
    the record was read (after its end event completed; R - E is the reporting lag, which bounds clock drift).
  vllm-step-anchor dp=D wall=W sync_us=U pid=P
    the anchor: W the Unix time of the anchor event, taken between two device synchronizations U microseconds apart.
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

    def read(self):
        rec = read0(self)
        since = state["anchor"].elapsed_time(self.start)
        s = state["wall"] + since / 1000.0
        if since >= REANCHOR_MS:  # chain the anchor (see the header): this start event, at its wall time
            state["anchor"], state["wall"] = self.start, s
        OUT.put(STEP_LINE.format(dp=state["dp"], i=rec.iteration_index, start=s, end=s + rec.elapsed_ms / 1000.0,
                                 gpu_ms=rec.elapsed_ms, ctx_reqs=rec.num_ctx_requests, ctx_tokens=rec.num_ctx_tokens,
                                 gen_reqs=rec.num_generation_requests, gen_tokens=rec.num_generation_tokens,
                                 dummy=int(bool(rec.is_dummy)), read=wall()))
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
    sys.meta_path.insert(0, _Finder())
    atexit.register(OUT.flush)
