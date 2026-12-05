#!/usr/bin/env python3
"""CPU tests for amd_kernels_bench.py: argument parsing, --help without torch or amd_kernels, the cache variables and
the shape arithmetic at the DEP8 C=1024 decode shape (83 requests x 6 rows, context 196,608)."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import amd_kernels_bench as bench  # noqa: E402


def test_help_and_parsing_need_no_torch() -> None:
    # a Python that cannot import torch or amd_kernels still parses and prints --help
    env = dict(os.environ, PYTHONPATH="")
    code = ("import sys; sys.modules['torch'] = None; sys.modules['amd_kernels'] = None; "
            f"sys.path.insert(0, {str(HERE)!r}); import amd_kernels_bench as b; "
            "a = b.parse_args(['indexer', '--mode', 'dense', '--entries', '98304', '--max-ctx', '524288']); "
            "print(a.layout['rows'])")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True)
    assert out.stdout.strip() == "498"
    h = subprocess.run([sys.executable, str(HERE / "amd_kernels_bench.py"), "--help"], capture_output=True, text=True)
    assert h.returncode == 0 and "sparse-mla" in h.stdout and "--cache-dir" in h.stdout


def test_sparse_mla_defaults_and_layout() -> None:
    a = bench.parse_args(["sparse-mla"])
    assert (a.requests, a.rows_per_request, a.context, a.ratio, a.window, a.topk, a.block, a.samples, a.warmup,
            a.seed, a.flush_mib) == (83, 6, 196608, 2, 128, 512, 64, 30, 5, 7001, 512)
    L = a.layout
    assert L["rows"] == 498 and L["ring_rows"] == 256 and L["history_rows"] == 98304
    assert L["main_cache_pages"] == 83 * 256 // 64 == 332 and L["extra_cache_pages"] == 83 * 98304 // 64
    assert L["window_rows_per_row"] == [128] * 6 and L["selected_rows_per_row"] == [512] * 6
    assert L["main_indices"] == 498 * 128 and L["extra_indices"] == 498 * 512
    assert L["q_bytes"] == 498 * 64 * 512 and L["extra_cache_bytes"] == 83 * 98304 * 512


def test_short_context_selects_its_visible_rows_and_spreads_them() -> None:
    L = bench.mla_layout(2, 6, 100, 2, 128, 512, 64)
    assert bench.row_positions(100, 6) == [94, 95, 96, 97, 98, 99]
    assert L["window_rows_per_row"] == [95, 96, 97, 98, 99, 100]
    assert L["selected_rows_per_row"] == [47, 48, 48, 49, 49, 50]
    assert L["history_rows"] == 64 and L["ring_rows"] == 256  # ceil(134 / 64) + 1 pages
    assert bench.spread_rows(10, 4) == [0, 2, 5, 7] and bench.spread_rows(3, 512) == [0, 1, 2]
    assert bench.spread_rows(98301, 512)[-1] == 511 * 98301 // 512


def test_indexer_layout_and_refusals() -> None:
    a = bench.parse_args(["indexer", "--mode", "consumer", "--entries", "196608", "--max-ctx", "1048576"])
    assert a.seed == 7101 and a.layout == {"rows": 498, "pages_per_request": 3072, "topk_out_shape": [498, 512],
                                           "candidates_shape": [498, 2048]}
    for argv in (["indexer", "--mode", "dense", "--entries", "600000", "--max-ctx", "524288"],
                 ["indexer", "--mode", "other", "--entries", "1", "--max-ctx", "1"],
                 ["sparse-mla", "--samples", "0"], ["sparse-mla", "--context", "4"]):
        with pytest.raises(SystemExit):
            bench.parse_args(argv)


def test_cache_dir_points_every_cache_below_it(tmp_path) -> None:
    env = bench.cache_env(str(tmp_path))
    assert env["HOME"] == str(tmp_path) and env["TRITON_CACHE_DIR"] == str(tmp_path / "triton")
    assert all(v.startswith(str(tmp_path)) for v in env.values())
    assert set(env) == {"HOME", "XDG_CACHE_HOME", "FLYDSL_AUTOTUNE_CACHE_DIR", "TRITON_CACHE_DIR"}
    assert bench.cache_env(None) == {}
