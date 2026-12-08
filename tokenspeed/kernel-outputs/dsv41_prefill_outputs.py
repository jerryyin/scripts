#!/usr/bin/env python3
"""Write DeepSeek V4.1 dense-prefill outputs for a cross-revision bit-identity check.

  dsv41_prefill_outputs.py --out-dir DIR [--seed 41] [--check] [--no-write] CASE...

GPU work (run it under the GPU lease). Run once per TokenSpeed tree, with that tree's
tokenspeed-kernel/python and tokenspeed-kernel-amd/python first on PYTHONPATH; it needs upstream's
``tokenspeed_kernel.ops.attention.dsv41.dense_prefill``. Every case builds the same seeded inputs on every
tree, calls dense_prefill with the normal kernel selection (no override, no solution), and writes the
BF16 output's raw bytes to <out-dir>/<case with ":" as "_">.bin, so two trees' files compare byte for byte
(numerics/compare.py --dtype bf16 --threshold 0, or their SHA-256). A CASE is
  TOKENS:HEADS:WIDTH   selected attention: q [TOKENS, HEADS, 512], a max(4096, WIDTH)-row workspace,
                       indices uniform over its rows, every third token (from the second) half the width
  draft:REQUESTS:HEADS the DSpark draft window: 5 block rows per request select its 128-row window plus the
                       5-row block (133 rows), the first row's first 7 entries -1
Inputs come from one torch.Generator on the device seeded with --seed (default 41), in the order q, kv,
indices, sink (selected) or kv, q, sink (draft). One line per case on stdout: case, the kernel
select_kernel picks for it, elements, sha256 of the output bytes. --check adds the output's non-finite
count (the output starts as NaN, so it counts elements never written) and the largest absolute difference
from the torch reference (tokenspeed_kernel.numerics.torch.attention.dsv41.torch_dsv41_dense_attention)
over the token rows check_rows() picks: both ends, the middle, and the rows on both sides of q's 2 GiB
byte and 2**31 element offsets. --no-write skips the file.
"""

from __future__ import annotations

import argparse
import hashlib
import os

DRAFT_WINDOW, DRAFT_BLOCK = 128, 5


def parse_case(case: str) -> tuple:
    """("selected", tokens, heads, width) or ("draft", requests, heads); ValueError naming the forms."""
    fields = case.split(":")
    numbers = fields[1:] if fields[0] == "draft" else fields
    if (len(fields) != 3 or not all(f.isdigit() and int(f) > 0 for f in numbers)):
        raise ValueError(f"case {case!r}: expected TOKENS:HEADS:WIDTH or draft:REQUESTS:HEADS (positive integers)")
    if fields[0] == "draft":
        return ("draft", int(fields[1]), int(fields[2]))
    return ("selected", *map(int, fields))


def case_file(out_dir: str, case: str) -> str:
    return os.path.join(out_dir, case.replace(":", "_") + ".bin")


def check_rows(tokens: int, heads: int) -> list[int]:
    """Token rows --check compares: both ends, the middle, and both sides of q's 2 GiB and 2**31-element rows."""
    gib2_row, elements_row = 2**30 // (heads * 512), 2**31 // (heads * 512)
    spread = {0, 1, tokens // 2, tokens - 2, tokens - 1, gib2_row - 1, gib2_row, elements_row - 1, elements_row}
    return sorted(r for r in spread if 0 <= r < tokens)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--no-write", action="store_true")
    parser.add_argument("cases", nargs="+")
    args = parser.parse_args(argv)
    try:
        args.parsed = [parse_case(c) for c in args.cases]
    except ValueError as error:
        parser.error(str(error))
    return args


def _select(q, indices, lens) -> str:
    """The kernel dense_prefill selects for these tensors (its own select_kernel call)."""
    from tokenspeed_kernel.selection import select_kernel
    from tokenspeed_kernel.signature import dense_tensor_format, format_signature

    return select_kernel(
        "attention", "dsv41_dense_prefill",
        format_signature(q=dense_tensor_format(q.dtype), kv=dense_tensor_format(q.dtype)),
        traits={"num_q_heads": int(q.shape[1]), "head_dim": int(q.shape[-1]),
                "selected_width": int(indices.shape[1]), "cache_layout": "dense_workspace",
                "metadata_dtypes": frozenset({indices.dtype, lens.dtype}), "sinks": True},
        solution=None, override=None,
    ).name


def _selected_case(tokens, heads, width, seed):
    import torch

    generator = torch.Generator(device="cuda").manual_seed(seed)
    kv_rows = max(4096, width)
    q = torch.randn((tokens, heads, 512), dtype=torch.bfloat16, device="cuda", generator=generator)
    kv = torch.randn((kv_rows, 512), dtype=torch.bfloat16, device="cuda", generator=generator)
    indices = torch.randint(0, kv_rows, (tokens, width), dtype=torch.int32, device="cuda", generator=generator)
    lens = torch.full((tokens,), width, dtype=torch.int32, device="cuda")
    lens[1::3] = width // 2
    sink = torch.randn(heads, dtype=torch.float32, device="cuda", generator=generator)
    return q, kv, indices, lens, sink


def _draft_case(requests, heads, seed, window=DRAFT_WINDOW, block=DRAFT_BLOCK):
    import torch

    generator = torch.Generator(device="cuda").manual_seed(seed)
    width = window + block
    kv = torch.randn((requests * width, 512), dtype=torch.bfloat16, device="cuda", generator=generator)
    rows = torch.arange(requests * width, dtype=torch.int32, device="cuda")
    indices = rows.view(requests, width).repeat_interleave(block, dim=0).contiguous()
    indices[0, :7] = -1
    q = torch.randn((requests * block, heads, 512), dtype=torch.bfloat16, device="cuda", generator=generator)
    lens = torch.full((requests * block,), width, dtype=torch.int32, device="cuda")
    sink = torch.randn(heads, dtype=torch.float32, device="cuda", generator=generator)
    return q, kv, indices, lens, sink


def main(argv=None) -> int:
    args = parse_args(argv)
    import torch
    from tokenspeed_kernel.ops.attention.dsv41 import dense_prefill

    os.makedirs(args.out_dir, exist_ok=True)
    for case, parsed in zip(args.cases, args.parsed):
        if parsed[0] == "draft":
            q, kv, indices, lens, sink = _draft_case(parsed[1], parsed[2], args.seed)
        else:
            q, kv, indices, lens, sink = _selected_case(*parsed[1:], args.seed)
        out = torch.full_like(q, float("nan"))
        dense_prefill(q, kv, indices, lens, sink, 512**-0.5, out=out, lse=None, override=None, solution=None)
        torch.cuda.synchronize()
        chunks = out.view(torch.int16).reshape(-1).split(1 << 28)
        digest = hashlib.sha256()
        for chunk in chunks:
            digest.update(chunk.cpu().numpy().tobytes())
        line = [case, _select(q, indices, lens), str(out.numel()), digest.hexdigest()]
        if not args.no_write:
            with open(case_file(args.out_dir, case), "wb") as f:
                for chunk in chunks:
                    f.write(chunk.cpu().numpy().tobytes())
        if args.check:
            from tokenspeed_kernel.numerics.torch.attention.dsv41 import torch_dsv41_dense_attention

            rows = torch.tensor(check_rows(q.shape[0], q.shape[1]), device="cuda")
            expected = torch_dsv41_dense_attention(q[rows], kv, indices[rows], lens[rows], sink, 512**-0.5)[0]
            diff = (out[rows].float() - expected.float()).abs().max().item()
            nonfinite = (~out.isfinite()).sum().item()
            line += [f"nonfinite={nonfinite}", f"rows={rows.tolist()}", f"max_abs_diff={diff:.3e}"]
        print(*line, flush=True)
        del q, kv, indices, lens, sink, out, chunks
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
