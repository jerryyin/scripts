#!/usr/bin/env python3
"""Read a vLLM DeepSeek V4.1 expert plan (EPLB) and count the replicas per expert in every layer.

  expert_plan.py replicas PLAN.npz [--json OUT]

vLLM's ROCm DeepSeek V4.1 path ships its expert placement plans as NumPy archives (for example
vllm/models/deepseek_v41/amd/configs/expert_plan_S49.npz in vLLM's image: 49 slots per rank on 8 ranks) holding
phys2log [layers, slots], the logical expert each physical slot serves. A logical expert with several slots is
replicated; under the D'Hondt split vLLM plans with, an expert holding r replicas carries at least (r - 1) times the
load of every unreplicated expert of its layer.

replicas prints "L layers, E experts, S slots" (E = the largest expert id + 1) and, per distinct replica histogram
(most layers first), "N layers: {replicas: experts}"; --json also writes the per-layer histograms and the plan's
shape. read_plan and replica_histograms are importable. Needs numpy; no GPU, no vLLM.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys


def read_plan(path: str):
    """phys2log of a vLLM expert plan archive as an int64 [layers, slots] array (no pickled objects)."""
    import numpy as np
    with np.load(path, allow_pickle=False) as plan:
        if "phys2log" not in plan.files:
            raise ValueError(f"{path}: no phys2log array (holds {plan.files})")
        p2l = plan["phys2log"].astype(np.int64)
    if p2l.ndim != 2 or p2l.size == 0 or p2l.min() < 0:
        raise ValueError(f"{path}: phys2log {p2l.shape} is not a [layers, slots] map of expert ids")
    return p2l


def replica_histograms(p2l) -> list[dict[int, int]]:
    """Per layer {replicas: experts holding that many slots}, over experts 0 .. max id (an expert without a slot
    counts at 0 replicas)."""
    import numpy as np
    experts = int(p2l.max()) + 1
    return [dict(sorted(collections.Counter(np.bincount(row, minlength=experts).tolist()).items())) for row in p2l]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("replicas", help="replicas per expert in every layer of a plan")
    r.add_argument("plan", help="vLLM expert plan .npz (phys2log [layers, slots])")
    r.add_argument("--json", help="write the per-layer histograms here")
    a = ap.parse_args(argv)
    try:
        p2l = read_plan(a.plan)
    except (OSError, ValueError) as exc:
        ap.error(str(exc))
    hists = replica_histograms(p2l)
    layers, slots = p2l.shape
    experts = int(p2l.max()) + 1
    print(f"{layers} layers, {experts} experts, {slots} slots")
    groups = collections.Counter(tuple(h.items()) for h in hists)
    for key, n in sorted(groups.items(), key=lambda kv: -kv[1]):
        print(f"{n} layers: {dict(key)}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"layers": layers, "experts": experts, "slots": slots,
                       "replicas_per_layer": [{str(k): v for k, v in h.items()} for h in hists]}, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
