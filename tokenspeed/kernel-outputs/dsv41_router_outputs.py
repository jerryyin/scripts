#!/usr/bin/env python3
"""Run TokenSpeed's DeepSeek V4.1 router route on vLLM's dumped inputs; write its outputs and compare.

  dsv41_router_outputs.py --dump-dir DIR --out-dir OUT [--json FILE] [CASE...]

GPU work (run it under the GPU lease), once per TokenSpeed tree, with that tree's tokenspeed-kernel/python and
tokenspeed-kernel-amd/python first on PYTHONPATH. DIR holds the toolkit's vllm/amd-kernels/amd_kernels_bench.py
router --dump files (<case>.dump.json and the raw arrays it names); CASE names some of them (default every
<case>.dump.json in DIR, sorted). For each case it runs, on the same input bytes:
  topk, prompt-topk   TokenSpeed's sqrt-softplus top-k with its normal kernel selection
                      (tokenspeed_kernel.ops.moe.moe_topk(logits, top_k, "sqrt_softplus", "topk", renormalize,
                      scale, correction_bias=bias)), FP32 weights, int32 ids;
  remap               TokenSpeed's per-route hashed replica choice (dispatch_topk_ids_hashed) over vLLM's plan
                      tables (l2p as [experts, R] replicas, count as num_replicas) and salt, on vLLM's input ids;
writes OUT/<case>.ts.<name>.<i32|f32> (raw little-endian), and prints one line a case: case, rows, the selected
kernel, the SHA-256 of each TokenSpeed output (two trees' lines compare byte for byte), and against vLLM's dumped
outputs (compare_topk / compare_remap): ids rows equal in order and as sets, weights bitwise equal, their largest
absolute and relative difference; remap: routes equal. --json writes the lines' fields as a JSON list.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os

import numpy as np

DTYPES = {"f32": np.float32, "i32": np.int32}


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dump-dir", required=True, help="amd_kernels_bench.py router --dump directory")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--json", help="also write the cases' fields here")
    parser.add_argument("cases", nargs="*", help="case names (default: every <case>.dump.json in --dump-dir)")
    return parser.parse_args(argv)


def case_names(dump_dir: str, cases: list) -> list:
    """The cases to run: the named ones, else every <case>.dump.json in dump_dir, sorted."""
    if cases:
        return list(cases)
    return sorted(os.path.basename(p)[: -len(".dump.json")] for p in glob.glob(os.path.join(dump_dir, "*.dump.json")))


def load_case(dump_dir: str, case: str) -> tuple:
    """(manifest, {name: numpy array}) of one dumped case."""
    with open(os.path.join(dump_dir, f"{case}.dump.json")) as fh:
        manifest = json.load(fh)
    arrays = {}
    for name, f in manifest["files"].items():
        data = np.fromfile(os.path.join(dump_dir, f["file"]), dtype=DTYPES[f["dtype"]])
        arrays[name] = data.reshape(f["shape"])
    return manifest, arrays


def compare_topk(ts_ids, ts_weights, v_ids, v_weights) -> dict:
    """TokenSpeed's ids and weights against vLLM's on the same logits: rows equal in order and as sets, weights
    bitwise equal (where the row's ids match in order) and their largest absolute and relative difference."""
    ts_ids, v_ids = np.asarray(ts_ids, np.int64), np.asarray(v_ids, np.int64)
    ts_w, v_w = np.asarray(ts_weights, np.float32), np.asarray(v_weights, np.float32)
    in_order = (ts_ids == v_ids).all(axis=1)
    as_sets = (np.sort(ts_ids, axis=1) == np.sort(v_ids, axis=1)).all(axis=1)
    same = in_order[:, None]
    diff = np.abs(ts_w.astype(np.float64) - v_w.astype(np.float64))
    rel = diff / np.maximum(np.abs(v_w.astype(np.float64)), np.finfo(np.float32).tiny)
    return {
        "rows": int(ts_ids.shape[0]),
        "ids_rows_equal": int(in_order.sum()),
        "ids_sets_equal": int(as_sets.sum()),
        "weights_bitwise_equal": int(((ts_w.view(np.int32) == v_w.view(np.int32)) & same).sum()),
        "weights_compared": int(same.sum() * ts_w.shape[1]),
        "weights_max_abs": float(np.where(same, diff, 0.0).max(initial=0.0)),
        "weights_max_rel": float(np.where(same, rel, 0.0).max(initial=0.0)),
    }


def compare_remap(ts_out, v_out) -> dict:
    ts_out, v_out = np.asarray(ts_out, np.int64), np.asarray(v_out, np.int64)
    return {"routes": int(ts_out.size), "routes_equal": int((ts_out == v_out).sum())}


def sha256(array) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def run_case(manifest: dict, arrays: dict) -> tuple:
    """TokenSpeed's outputs ({name: numpy array}) and the kernel it selected; imports TokenSpeed (GPU)."""
    import torch
    from tokenspeed_kernel.ops import moe as moe_ops

    dev = torch.device("cuda")
    if manifest["part"] == "remap":
        dispatch = moe_ops.ExpertDispatch(
            torch.from_numpy(np.ascontiguousarray(arrays["l2p"])).to(dev),
            torch.from_numpy(np.ascontiguousarray(arrays["count"])).to(dev))
        ids = torch.from_numpy(np.ascontiguousarray(arrays["in"])).to(dev)
        out = moe_ops.dispatch_topk_ids_hashed(ids, dispatch, int(manifest["salt"]))
        torch.cuda.synchronize()
        return {"out": out.cpu().numpy()}, "dispatch_topk_ids_hashed"
    from tokenspeed_kernel.selection import select_kernel
    from tokenspeed_kernel.signature import dense_tensor_format, format_signature

    logits = torch.from_numpy(np.ascontiguousarray(arrays["logits"])).to(dev)
    bias = torch.from_numpy(np.ascontiguousarray(arrays["bias"])).to(dev)
    top_k, renormalize = int(manifest["top_k"]), bool(manifest["renormalize"])
    weights, ids = moe_ops.moe_topk(logits, top_k, "sqrt_softplus", "topk", renormalize, float(manifest["scale"]),
                                    correction_bias=bias)
    torch.cuda.synchronize()
    # the kernel moe_topk selects for these logits (its own traits)
    kernel = select_kernel("moe", "topk", format_signature(router_logits=dense_tensor_format(logits.dtype)),
                           traits={"tokens": int(logits.shape[0]), "experts": int(logits.shape[1]), "top_k": top_k,
                                   "renormalize": renormalize, "routing_kind": "bias",
                                   "score_function": "sqrt_softplus"}).name
    return {"ids": ids.to(torch.int32).cpu().numpy(), "weights": weights.float().cpu().numpy()}, kernel


def main(argv=None) -> int:
    a = parse_args(argv)
    os.makedirs(a.out_dir, exist_ok=True)
    rows = []
    for case in case_names(a.dump_dir, a.cases):
        manifest, arrays = load_case(a.dump_dir, case)
        outs, kernel = run_case(manifest, arrays)
        line = {"case": case, "part": manifest["part"], "rows": int(manifest["rows"]), "kernel": kernel}
        for name, array in outs.items():
            suffix = "f32" if array.dtype == np.float32 else "i32"
            array.astype(DTYPES[suffix]).tofile(os.path.join(a.out_dir, f"{case}.ts.{name}.{suffix}"))
            line[f"sha256_{name}"] = sha256(array.astype(DTYPES[suffix]))
        if manifest["part"] == "remap":
            line.update(compare_remap(outs["out"], arrays["out"]))
        else:
            line.update(compare_topk(outs["ids"], outs["weights"], arrays["ids"], arrays["weights"]))
        rows.append(line)
        print(" ".join(f"{k}={v}" for k, v in line.items()), flush=True)
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(rows, fh, indent=1)
            fh.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
