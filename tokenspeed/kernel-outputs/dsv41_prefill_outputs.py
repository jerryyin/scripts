#!/usr/bin/env python3
"""Write DeepSeek V4.1 dense-prefill outputs for a cross-revision bit-identity check.

  dsv41_prefill_outputs.py --out-dir DIR [--seed 41] [--check] [--strict] [--no-write] CASE...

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
  serving:TOKENS:START:RATIO:HEADS
                       a serving layout: a chunk of TOKENS at position START over a workspace of [up to 127
                       rows of sliding-window prefix | the chunk | (START+TOKENS)//RATIO compressed history
                       rows]; each token selects its 128-row window (-1 before position 0), and with RATIO > 0
                       (a compressed layer) up to 512 history rows by seeded top-k among those it may see,
                       padded with -1 to width 640. START 0 gives -1 holes; RATIO 0 is the width-128 window only
  wide:TOKENS:HEADS:WIDTH
                       the 64-bit row gather against the 32-bit one on the same rows: indices in [-1, 2**21 - 1)
                       and lens in [0, WIDTH], each call made on a workspace of 2**21 + 4096 rows (above 2 GiB)
                       and on its first 2**21 - 1 rows (below 2 GiB); the file is the wide call's output and the
                       line adds mismatches=N, the BF16 elements that differ between the two (0 expected)
Inputs come from one torch.Generator on the device seeded with --seed (default 41), in the order q, kv,
indices, sink (selected) or kv, q, sink (draft), top-k scores, q, kv, sink (serving), or kv, indices, lens,
q, sink (wide). One line per case on stdout: case, the kernel select_kernel picks for it, elements, sha256
of the output bytes (serving adds holes=N, the -1 entries of its indices). --check adds the output's non-finite
count (the output starts as NaN, so it counts elements never written) and the largest absolute difference
from the torch reference (tokenspeed_kernel.numerics.torch.attention.dsv41.torch_dsv41_dense_attention)
over the token rows check_rows() picks: both ends, the middle, and the rows on both sides of q's 2 GiB
byte and 2**31 element offsets. --strict also calls the gfx950 sparse kernel in its index-checking form
(gluon_dsv41_dense_prefill_sparse_gfx950 with assume_compact_indices=False, on trees that have it, upstream
main up to its hole fix) for every serving case of 64 or 128 heads and width 640, writing
<case>.strict.bin and adding strict=<sha256>: the reference a tree that stops attending -1 holes is
compared with. --no-write skips the files.
"""

from __future__ import annotations

import argparse
import hashlib
import os

DRAFT_WINDOW, DRAFT_BLOCK = 128, 5


WIDE_ROWS = 1 << 21  # the 32-bit gather's row bound: rows below 2**21 - 1 of 512 BF16 stay under 2 GiB
FORMS = ("TOKENS:HEADS:WIDTH, draft:REQUESTS:HEADS, serving:TOKENS:START:RATIO:HEADS (START and RATIO may be 0) "
         "or wide:TOKENS:HEADS:WIDTH")


def parse_case(case: str) -> tuple:
    """("selected", tokens, heads, width), ("draft", requests, heads), ("serving", tokens, start, ratio, heads)
    or ("wide", tokens, heads, width); ValueError naming the forms."""
    fields = case.split(":")
    kind = fields[0] if fields[0] in ("draft", "serving", "wide") else "selected"
    numbers = fields if kind == "selected" else fields[1:]
    count = {"selected": 3, "draft": 2, "serving": 4, "wide": 3}[kind]
    may_be_zero = {1, 2} if kind == "serving" else set()  # START, RATIO
    if len(numbers) != count or not all(
        f.isdigit() and (int(f) > 0 or (i in may_be_zero and int(f) == 0)) for i, f in enumerate(numbers)
    ):
        raise ValueError(f"case {case!r}: expected {FORMS} (positive integers)")
    return (kind, *map(int, numbers))


def case_file(out_dir: str, case: str) -> str:
    return os.path.join(out_dir, case.replace(":", "_") + ".bin")


def serving_rows(tokens: int, start: int, ratio: int) -> tuple[int, int]:
    """A serving case's (sliding-window prefix rows, workspace rows): prefix | chunk | compressed history."""
    prefix = min(start, 127)
    return prefix, prefix + tokens + ((start + tokens) // ratio if ratio else 0)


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
    parser.add_argument("--strict", action="store_true")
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


def _serving_case(tokens, start, ratio, heads, seed):
    import torch

    generator = torch.Generator(device="cuda").manual_seed(seed)
    prefix, rows = serving_rows(tokens, start, ratio)
    positions = start + torch.arange(tokens, device="cuda")
    window = positions[:, None] - torch.arange(127, -1, -1, device="cuda")
    indices = torch.where(window >= 0, window - (start - prefix), -1)
    if ratio:
        history = (start + tokens) // ratio
        scores = torch.rand(tokens, history, device="cuda", generator=generator)
        visible = torch.arange(history, device="cuda")[None, :] < ((positions + 1) // ratio)[:, None]
        values, picked = scores.masked_fill(~visible, -1.0).topk(min(512, history), dim=1)
        picked = torch.where(values >= 0, picked + prefix + tokens, -1)
        indices = torch.cat((indices, torch.nn.functional.pad(picked, (0, 512 - picked.shape[1]), value=-1)), dim=1)
    q = torch.randn((tokens, heads, 512), dtype=torch.bfloat16, device="cuda", generator=generator)
    kv = torch.randn((rows, 512), dtype=torch.bfloat16, device="cuda", generator=generator)
    lens = torch.full((tokens,), indices.shape[1], dtype=torch.int32, device="cuda")
    sink = torch.randn(heads, dtype=torch.float32, device="cuda", generator=generator)
    return q, kv, indices.to(torch.int32).contiguous(), lens, sink


def _wide_case(tokens, heads, width, seed):
    import torch

    generator = torch.Generator(device="cuda").manual_seed(seed)
    kv = torch.randn((WIDE_ROWS + 4096, 512), dtype=torch.bfloat16, device="cuda", generator=generator)
    indices = torch.randint(-1, WIDE_ROWS - 1, (tokens, width), dtype=torch.int32, device="cuda", generator=generator)
    lens = torch.randint(0, width + 1, (tokens,), dtype=torch.int32, device="cuda", generator=generator)
    q = torch.randn((tokens, heads, 512), dtype=torch.bfloat16, device="cuda", generator=generator)
    sink = torch.randn(heads, dtype=torch.float32, device="cuda", generator=generator)
    return q, kv, indices, lens, sink


def _sha256(chunks) -> str:
    digest = hashlib.sha256()
    for chunk in chunks:
        digest.update(chunk.cpu().numpy().tobytes())
    return digest.hexdigest()


def _write(path: str, chunks) -> None:
    with open(path, "wb") as f:
        for chunk in chunks:
            f.write(chunk.cpu().numpy().tobytes())


def main(argv=None) -> int:
    args = parse_args(argv)
    import torch
    from tokenspeed_kernel.ops.attention.dsv41 import dense_prefill

    os.makedirs(args.out_dir, exist_ok=True)
    for case, parsed in zip(args.cases, args.parsed):
        make = {"draft": _draft_case, "selected": _selected_case, "serving": _serving_case, "wide": _wide_case}
        q, kv, indices, lens, sink = make[parsed[0]](*parsed[1:], args.seed)
        out = torch.full_like(q, float("nan"))
        dense_prefill(q, kv, indices, lens, sink, 512**-0.5, out=out, lse=None, override=None, solution=None)
        torch.cuda.synchronize()
        chunks = out.view(torch.int16).reshape(-1).split(1 << 28)
        line = [case, _select(q, indices, lens), str(out.numel()), _sha256(chunks)]
        if not args.no_write:
            _write(case_file(args.out_dir, case), chunks)
        if parsed[0] == "serving":
            line.append(f"holes={int((indices < 0).sum())}")
        if parsed[0] == "wide":
            narrow = torch.full_like(q, float("nan"))
            dense_prefill(q, kv[: WIDE_ROWS - 1], indices, lens, sink, 512**-0.5, out=narrow, lse=None,
                          override=None, solution=None)
            torch.cuda.synchronize()
            line.append(f"mismatches={int((out.view(torch.int16) != narrow.view(torch.int16)).sum())}")
            del narrow
        if args.strict and parsed[0] == "serving" and q.shape[1] in (64, 128) and indices.shape[1] == 640:
            from tokenspeed_kernel_amd.ops.gfx950.attention.dsv41.dense_prefill_sparse import (
                gluon_dsv41_dense_prefill_sparse_gfx950 as sparse,
            )

            strict = sparse(q, kv, indices, lens, sink, 512**-0.5, out=None, assume_compact_indices=False)
            torch.cuda.synchronize()
            strict_chunks = strict.view(torch.int16).reshape(-1).split(1 << 28)
            line.append(f"strict={_sha256(strict_chunks)}")
            if not args.no_write:
                _write(case_file(args.out_dir, case)[: -len(".bin")] + ".strict.bin", strict_chunks)
            del strict, strict_chunks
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
