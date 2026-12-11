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
    assert a.seed == 7101 and a.layout == {"rows": 498, "pages_per_request": 3072, "entries_total": 83 * 196608,
                                           "entries_max": 196608, "page_entries": 64, "topk_out_shape": [498, 512],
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


def test_live_and_launched_rows_and_swa_only() -> None:
    a = bench.parse_args(["sparse-mla", "--requests", "90", "--live-rows", "539", "--launched-rows", "676"])
    L = a.layout
    assert (L["rows"], L["live_rows"]) == (676, 539) and L["q_bytes"] == 676 * 64 * 512
    assert L["main_indices"] == 539 * 128 and L["extra_indices"] == 539 * 512
    L0 = bench.parse_args(["sparse-mla", "--requests", "43", "--live-rows", "256", "--launched-rows", "256",
                           "--ratio", "0"]).layout
    assert (L0["rows"], L0["live_rows"], L0["history_rows"], L0["extra_cache_pages"]) == (256, 256, 0, 0)
    assert L0["main_indices"] == 256 * 128 and L0["extra_indices"] == 0
    assert bench.served_rows(90, 6) == (540, 540) and bench.served_rows(90, 6, 539) == (539, 540)
    assert bench.case_name(a) == "r2-l539-q676" and bench.case_name(bench.parse_args(["sparse-mla"])) == "r2-l498-q498"
    for argv in (["--requests", "90", "--live-rows", "534"], ["--requests", "90", "--live-rows", "541"],
                 ["--requests", "90", "--live-rows", "539", "--launched-rows", "538"], ["--ratio", "-1"]):
        with pytest.raises(SystemExit):
            bench.parse_args(["sparse-mla", *argv])


def test_indexer_entries_list_pages_and_new_modes(tmp_path) -> None:
    """--entries-list (comma list or JSON file) sets one entry count a request and --requests; --page-entries sizes
    the pages; walk and consumer-scores parse."""
    a = bench.parse_args(["indexer", "--mode", "walk", "--entries-list", "100,700,64", "--max-ctx", "524288"])
    assert a.requests == 3 and a.layout["rows"] == 18 and a.layout["pages_per_request"] == [2, 11, 1]
    assert a.layout["entries_total"] == 864 and a.layout["entries_max"] == 700
    f = tmp_path / "entries.json"
    f.write_text("[1000, 3000]")
    a = bench.parse_args(["indexer", "--mode", "consumer-scores", "--entries-list", str(f), "--page-entries", "128",
                          "--max-ctx", "1048576"])
    assert a.requests == 2 and a.layout["pages_per_request"] == [8, 24] and a.layout["page_entries"] == 128
    with pytest.raises(SystemExit):
        bench.parse_args(["indexer", "--mode", "walk", "--entries-list", "600000", "--max-ctx", "524288"])
    with pytest.raises(SystemExit):
        bench.parse_args(["indexer", "--mode", "walk", "--entries", "1", "--entries-list", "1", "--max-ctx", "8"])


def test_result_json_names_the_amd_kernels_entry_and_mode(tmp_path, monkeypatch) -> None:
    """The --out JSON's "kernel" is the amd_kernels entry timed (the indexer's with its mode), not the subcommand,
    which is "subcommand" (the subcommand's argparse key, also "kernel", once overwrote the entry); main() runs
    with stand-ins for torch, dist_timing and the call."""
    import json
    import types
    fake_torch = types.SimpleNamespace(device=lambda name: name)
    fake_timing = types.SimpleNamespace(
        l2_flush=lambda size: (lambda: None), graph_capture=lambda call: types.SimpleNamespace(replay=call),
        time_calls=lambda fn, n, before: [1.0e-6] * n, runtime_versions=lambda: {"torch": "stand-in"},
        samples_us=lambda samples: {"p50_us": 1.0, "samples_us": [1.0] * len(samples)})
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "dist_timing", fake_timing)
    monkeypatch.setattr(bench, "indexer_call", lambda a, torch, dev: (lambda: None))
    monkeypatch.setattr(bench, "sparse_mla_call", lambda a, torch, dev: (lambda: None))
    cases = [(["indexer", "--mode", "walk", "--entries-list", "100,700", "--max-ctx", "524288"],
              "amd_kernels.indexer.indexer_mxfp4_h32_d128_top512 (walk)", "indexer"),
             (["indexer", "--mode", "consumer-scores", "--entries", "64", "--max-ctx", "64"],
              "amd_kernels.indexer.indexer_mxfp4_h32_d128_top512 (consumer-scores)", "indexer"),
             (["sparse-mla", "--requests", "90", "--live-rows", "539", "--launched-rows", "676"],
              "amd_kernels.attention.sparse_mla_decode", "sparse-mla")]
    for argv, entry, sub in cases:
        out = tmp_path / "res.json"
        assert bench.main([*argv, "--samples", "3", "--warmup", "0", "--out", str(out)]) == 0
        res = json.loads(out.read_text())
        assert res["kernel"] == entry and res["subcommand"] == sub, res
        assert list(res)[:2] == ["kernel", "subcommand"] and "out" not in res and "cache_dir" not in res
        if sub == "indexer":
            assert res["mode"] == argv[2] and "case" not in res
        else:
            assert res["case"] == "r2-l539-q676" and res["layout"]["rows"] == 676
    head = bench.describe(bench.parse_args(["sparse-mla"]))
    assert head["kernel"] == "amd_kernels.attention.sparse_mla_decode" and head["case"] == "r2-l498-q498"
