#!/usr/bin/env python3
"""Per-call device timing of a collective GPU call on every torch.distributed rank.

Generic core for timing one callable that all ranks call together (a layer with a token
exchange, a collective): each call is bracketed by its own CUDA/HIP events, ranks meet at a
barrier before every timed block, and the per-call times of all ranks are reduced to a per-rank
median and a max-over-ranks median per repetition (the step waits for the slowest rank), then to
median/min/max over repetitions. Works for eager calls and for CUDA-graph replay (pass
`graph.replay` as the callable; `graph_capture` captures one). One GPU without torch.distributed is the
same with no barrier: a kernel alone, each call preceded by an untimed L2 flush (`time_calls(...,
before=l2_flush())`), summarized per sample by `samples_us`. Also records whether the first call compiled kernels (files added
to the Triton cache) and which GPUs (HIP and amd-smi indices) and GPU processes were present,
through board/gpu-wait.py.

Pure functions (`parse_int_list`, `summarize`, `reduce_repetition`, `aggregate`, `samples_us`,
`parse_row_shape`, `copy_case`, `copy_rate`) need no GPU; tests in test_dist_timing.py. Project wrappers import
this module (for example tokenspeed/petit-layer/petit_layer.py, vllm/amd-kernels/).

Run alone it prints `gpu_context()`; `copy` (under the lease, one GPU) times one device-to-device tensor copy
alone, `dst[:R].copy_(src)` of a contiguous `[R, *ROW_SHAPE]` tensor into the first R rows of a contiguous
`[R + EXTRA, *ROW_SHAPE]` one (PyTorch's same-dtype contiguous copy: one hipMemcpyAsync device to device, the
`__amd_rocclr_copyBuffer` blit kernel), per R of `--rows`, eager and as graph replay:

  dist_timing.py copy --rows 592,8192 --row-shape 64,512 [--dtype bfloat16] [--extra-rows 0] [--warmup 5]
                      [--iters 50] [--reps 3] [--flush-mib 512] [--mode eager|graph|both] [--out JSON]

Each repetition is `--iters` calls timed by `time_calls` with an L2 flush before each call (`--flush-mib 0`: none);
per R and mode the JSON line gives the bytes copied, each repetition's median call (ms), the median, min and max over
repetitions, us per 1k rows and the copy's rate (bytes read plus written over the median call time, GB/s).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

SCRIPTS_ROOT = Path(__file__).resolve().parents[1]


def parse_int_list(text: str) -> list[int]:
    """'1,6,12' or '1 6 12' -> [1, 6, 12]; rejects empty lists, non-integers and values < 0."""
    items = [t for t in text.replace(",", " ").split() if t]
    if not items:
        raise ValueError("empty integer list")
    values = [int(t) for t in items]
    if any(v < 0 for v in values):
        raise ValueError(f"negative value in {text!r}")
    return values


def summarize(values: list[float]) -> dict:
    """Median, min, max, mean and count of a non-empty list."""
    if not values:
        raise ValueError("no values to summarize")
    return {"median": statistics.median(values), "min": min(values), "max": max(values),
            "mean": statistics.fmean(values), "n": len(values)}


def reduce_repetition(per_rank_calls: list[list[float]]) -> dict:
    """One timed block: per_rank_calls[rank][call] (ms) -> per-rank median and max-over-ranks median.

    The max over ranks is taken per call (call i is the same collective step on every rank), then
    the median over calls is reported.
    """
    lengths = {len(c) for c in per_rank_calls}
    if len(lengths) != 1 or 0 in lengths:
        raise ValueError(f"ranks timed different or zero call counts: {sorted(lengths)}")
    per_call_max = [max(calls) for calls in zip(*per_rank_calls)]
    return {"per_rank_median_ms": [statistics.median(c) for c in per_rank_calls],
            "max_over_ranks_median_ms": statistics.median(per_call_max),
            "max_over_ranks_min_ms": min(per_call_max), "max_over_ranks_max_ms": max(per_call_max)}


def aggregate(repetitions: list[dict]) -> dict:
    """Repetitions of reduce_repetition -> median/min/max over repetitions, per rank and max over ranks."""
    if not repetitions:
        raise ValueError("no repetitions")
    ranks = len(repetitions[0]["per_rank_median_ms"])
    return {
        "repetitions": len(repetitions),
        "per_rank_ms": [summarize([r["per_rank_median_ms"][k] for r in repetitions]) for k in range(ranks)],
        "max_over_ranks_ms": summarize([r["max_over_ranks_median_ms"] for r in repetitions]),
    }


def samples_us(samples_ms: list[float]) -> dict:
    """Per-call device times (ms, time_calls) of one kernel alone -> p50 (the sample at rank n // 2 of the sorted
    samples: the upper median for an even count), min and max, and every sample, all in us."""
    if not samples_ms:
        raise ValueError("no samples")
    us = [x * 1000.0 for x in samples_ms]
    srt = sorted(us)
    return {"p50_us": srt[len(srt) // 2], "min_us": srt[0], "max_us": srt[-1], "samples_us": us}


def file_sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def count_files(root) -> int:
    """Number of files below root (0 if it does not exist); used to see a JIT compile."""
    if not root or not os.path.isdir(root):
        return 0
    return sum(len(files) for _, _, files in os.walk(root))


# --- GPU part (imports torch lazily so the pure functions run anywhere) ----------------------

def time_calls(fn, iters: int, barrier=None, before=None) -> list[float]:
    """Run fn() iters times, each between its own timing events; returns per-call device ms.

    barrier() (e.g. torch.distributed.barrier) runs once before the block, after a device sync.
    before() runs before every call, outside its events (e.g. l2_flush(): the call then reads its inputs from
    memory, not from a cache the previous call warmed).
    """
    import torch
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    torch.cuda.synchronize()
    if barrier is not None:
        barrier()
    for i in range(iters):
        if before is not None:
            before()
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()
    return [s.elapsed_time(e) for s, e in zip(starts, ends)]


def l2_flush(nbytes: int = 512 << 20):
    """A callable that zeroes an nbytes device buffer (default 512 MiB, above MI355X's L2 and MALL): run before a
    timed call it evicts the call's inputs."""
    import torch
    buf = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
    return buf.zero_


def graph_capture(fn, warmup: int = 1):
    """fn captured as a CUDA/HIP graph on a side stream after `warmup` eager calls there; time graph.replay."""
    import torch
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        with torch.cuda.graph(graph, stream=stream):
            fn()
    torch.cuda.synchronize()
    return graph


def first_call(fn, cache_dir=None) -> tuple[object, dict]:
    """Host wall time of fn() including device sync, and files it added to cache_dir (JIT compile)."""
    import torch
    torch.cuda.synchronize()
    before = count_files(cache_dir)
    t0 = time.perf_counter()
    result = fn()
    torch.cuda.synchronize()
    wall = (time.perf_counter() - t0) * 1e3
    added = count_files(cache_dir) - before
    return result, {"host_ms": wall, "cache_files_added": added, "compiled": added > 0,
                    "cache_dir": cache_dir}


def _gpu_wait_module():
    spec = importlib.util.spec_from_file_location("gpu_wait", SCRIPTS_ROOT / "board" / "gpu-wait.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def appeared(before: dict, after: dict) -> dict:
    """GPU -> PIDs present in the after snapshot but not before (each snapshot: GPU -> [{pid, ...}]).

    amd-smi and KFD report host PIDs, which differ from os.getpid() inside a container, so a job
    cannot name its own entries; snapshot before its ranks touch the GPU and count what appeared
    (one per GPU for a one-rank-per-GPU job).
    """
    return {g: sorted({p["pid"] for p in after.get(g, [])} - {p["pid"] for p in before.get(g, [])})
            for g in after}


def gpu_context() -> dict:
    """HIP_VISIBLE_DEVICES, its amd-smi indices (by PCI bus, via board/gpu-wait.py), and processes
    (host PIDs; see appeared())."""
    out = {"HIP_VISIBLE_DEVICES": os.environ.get("HIP_VISIBLE_DEVICES"),
           "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES")}
    try:
        gw = _gpu_wait_module()
        bus_raw = gw.read_amd_smi_cmd(["static", "--bus"], None)
        nodes = gw.gpu_nodes(gw.KFD["topology_root"])
        index_of = {address: i for i, address in gw.amd_smi_buses(bus_raw).items()}
        hip_all = [index_of.get(address) for _, address in nodes]  # HIP id -> amd-smi index
        visible = out["HIP_VISIBLE_DEVICES"]
        hip = [int(v) for v in visible.split(",")] if visible else list(range(len(hip_all)))
        smi = [hip_all[h] for h in hip]
        out["hip_ids"] = hip
        out["amd_smi_indices"] = smi
        procs = gw.processes(gw.read_amd_smi(None))
        out["amd_smi_processes"] = {str(g): procs.get(g, []) for g in smi}
        holders = gw.memory_holders(smi, bus_raw, gw.KFD["topology_root"], gw.KFD["process_root"])
        out["kfd_vram_holders"] = {str(g): [{"pid": p, "vram_bytes": b} for p, b in v]
                                   for g, v in holders.items()}
    except Exception as error:  # record, never fail a measurement on telemetry
        out["error"] = f"{type(error).__name__}: {error}"
    out["utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return out


def runtime_versions() -> dict:
    import torch
    return {"torch": torch.__version__, "hip": torch.version.hip,
            "devices": [torch.cuda.get_device_properties(i).gcnArchName
                        for i in range(torch.cuda.device_count())]}


def git_head(path) -> dict:
    """Commit and number of dirty paths of a checkout (read-only git)."""
    def run(*args):
        return subprocess.run(["git", "-C", str(path), *args], capture_output=True, text=True).stdout
    return {"commit": run("rev-parse", "HEAD").strip(),
            "dirty_paths": len([l for l in run("status", "--porcelain").splitlines() if l.strip()])}


# --- copy: one device-to-device tensor copy alone ---------------------------------------------

DTYPE_BYTES = {"bfloat16": 2, "float16": 2, "float32": 4, "uint8": 1, "int32": 4}


def parse_row_shape(text: str) -> tuple[int, ...]:
    """'64,512' -> (64, 512): the shape of one row, every extent positive."""
    items = [t for t in text.replace(",", " ").split() if t]
    if not items or any(not t.isdigit() or int(t) <= 0 for t in items):
        raise ValueError(f"row shape {text!r}: expected positive integers such as 64,512")
    return tuple(int(t) for t in items)


def copy_case(rows: int, row_shape: tuple[int, ...], dtype: str) -> dict:
    """Bytes of one copy of `rows` rows of `row_shape` elements of `dtype`."""
    if dtype not in DTYPE_BYTES:
        raise ValueError(f"dtype {dtype!r}: one of {sorted(DTYPE_BYTES)}")
    row_bytes = DTYPE_BYTES[dtype]
    for extent in row_shape:
        row_bytes *= extent
    return {"rows": rows, "row_shape": list(row_shape), "dtype": dtype, "row_bytes": row_bytes,
            "bytes": rows * row_bytes}


def copy_rate(nbytes: int, ms: float) -> float:
    """GB/s (1e9 bytes) of a copy of nbytes taking ms: the bytes read plus the bytes written."""
    if ms <= 0:
        raise ValueError("copy time must be positive")
    return 2 * nbytes / (ms * 1e-3) / 1e9


def parse_copy_args(argv=None):
    import argparse

    ap = argparse.ArgumentParser(prog="dist_timing.py copy",
                                 description="time one device-to-device tensor copy alone on one GPU")
    ap.add_argument("--rows", required=True, help="rows R per case, e.g. 592,8192,22408,32768")
    ap.add_argument("--row-shape", required=True, help="one row's shape, e.g. 64,512")
    ap.add_argument("--dtype", default="bfloat16", choices=sorted(DTYPE_BYTES))
    ap.add_argument("--extra-rows", type=int, default=0,
                    help="rows of the destination after the R copied ones (the copy writes its first R rows)")
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--flush-mib", type=int, default=512, help="L2 flush before each timed call (0: none)")
    ap.add_argument("--mode", choices=("eager", "graph", "both"), default="both")
    ap.add_argument("--out", default=None, help="also write the JSON lines here")
    args = ap.parse_args(argv)
    try:
        args.rows_list = parse_int_list(args.rows)
        args.shape = parse_row_shape(args.row_shape)
        if any(r <= 0 for r in args.rows_list):
            raise ValueError("--rows must be positive")
    except ValueError as error:
        ap.error(str(error))
    if args.extra_rows < 0 or args.reps < 1 or args.iters < 1 or args.warmup < 0 or args.flush_mib < 0:
        ap.error("--extra-rows, --warmup and --flush-mib must be >= 0, --reps and --iters >= 1")
    return args


def time_copy(args) -> list[dict]:
    """One JSON-ready dict per (R, mode); see the module docstring."""
    import torch

    dtype = getattr(torch, args.dtype)
    flush = l2_flush(args.flush_mib << 20) if args.flush_mib else None
    modes = ("eager", "graph") if args.mode == "both" else (args.mode,)
    results = []
    for rows in args.rows_list:
        case = copy_case(rows, args.shape, args.dtype)
        src = torch.empty((rows, *args.shape), dtype=dtype, device="cuda")
        src.view(torch.uint8).random_()
        dst = torch.empty((rows + args.extra_rows, *args.shape), dtype=dtype, device="cuda")
        view = dst[:rows]

        def call():
            view.copy_(src)

        for _ in range(args.warmup):
            call()
        torch.cuda.synchronize()
        if not torch.equal(view.view(torch.uint8), src.view(torch.uint8)):
            raise RuntimeError(f"copy of {rows} rows did not reproduce its source")
        for mode in modes:
            fn = call if mode == "eager" else graph_capture(call).replay
            per_rep = [statistics.median(time_calls(fn, args.iters, before=flush)) for _ in range(args.reps)]
            summary = summarize(per_rep)
            results.append({**case, "mode": mode, "extra_rows": args.extra_rows, "iters": args.iters,
                            "flush_mib": args.flush_mib, "rep_median_ms": per_rep, "ms": summary,
                            "us_per_1k_rows": summary["median"] * 1e3 / rows * 1e3,
                            "gb_per_s": copy_rate(case["bytes"], summary["median"])})
        del src, dst, view
        torch.cuda.empty_cache()
    return results


def copy_main(argv=None) -> int:
    args = parse_copy_args(argv)
    import torch

    header = {"tool": "dist_timing.py copy", "argv": sys.argv[1:] if argv is None else list(argv),
              "gpu_context": gpu_context(), "runtime": runtime_versions(),
              "device": torch.cuda.get_device_properties(0).name}
    lines = [json.dumps(header)] + [json.dumps(r) for r in time_copy(args)]
    for line in lines:
        print(line, flush=True)
    if args.out:
        Path(args.out).write_text("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "copy":
        raise SystemExit(copy_main(sys.argv[2:]))
    print(json.dumps(gpu_context(), indent=1))
