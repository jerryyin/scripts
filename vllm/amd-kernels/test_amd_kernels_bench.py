#!/usr/bin/env python3
"""CPU tests for amd_kernels_bench.py: argument parsing, --help without torch or amd_kernels, the cache variables and
the shape arithmetic at the DEP8 C=1024 decode shape (83 requests x 6 rows, context 196,608)."""
from __future__ import annotations

import math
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


def test_prefill_indexer_layout_follows_vllm_split() -> None:
    """prefill-indexer: one request's chunk of C rows at S, row bounds (S + r + 1) // ratio, the logits width
    (S + C) // ratio, and the rows a launch takes within VLLM_SPARSE_INDEXER_MAX_LOGITS_MB (split_prefill_chunks)."""
    a = bench.parse_args(["prefill-indexer", "--chunk", "8192", "--start", "294912"])
    assert (a.ratio, a.page_entries, a.parts, a.seed, a.logits_mb) == (2, 64, ["both"], 7301, 512)
    L = a.layout
    assert L["width"] == 151552 and L["pages"] == 2368 and L["rows_per_launch"] == (512 << 20) // (4 * 151552) == 885
    assert L["launches"] == 10 and L["keys_scored"] == sum((294912 + r + 1) // 2 for r in range(8192))
    assert bench.describe(a)["case"] == "r2-c8192-s294912"
    b = bench.parse_args(["prefill-indexer", "--chunk", "2048", "--start", "0,73728", "--ratio", "1", "--source",
                          "--part", "logits,topk"])
    assert b.page_entries == 128 and b.starts == [0, 73728] and b.parts == ["logits", "topk"]
    assert b.layouts[0]["launches"] == 1 and b.layouts[0]["block_width"] == 256
    assert b.layouts[0]["keys_scored"] == 2098176 == bench.indexer_prefill_layout(2048, 0, 1, 128)["keys_scored"]
    assert bench.describe(b)["case"] == "r1-c2048-s0-source"
    for argv in (["prefill-indexer", "--chunk", "0", "--start", "0"],
                 ["prefill-indexer", "--chunk", "8", "--start", "0", "--part", "scores"],
                 ["prefill-indexer", "--chunk", "1", "--start", "0", "--ratio", "2"]):
        with pytest.raises(SystemExit):
            bench.parse_args(argv)


def test_prefill_indexer_check_rows_counts_overlap_and_ties() -> None:
    """--check-rows (PREFILL_INDEXER_CHECK_RULE): parsed (0 by default, refused below 0); prefill_indexer_check
    scores an exact selection 1.0 and exact, a tie at the boundary swapped for its equal still exact, a wrong pick
    below 1.0 and not exact, and a row bound below k takes k = the bound."""
    torch = pytest.importorskip("torch")
    assert bench.parse_args(["prefill-indexer", "--chunk", "64", "--start", "0"]).check_rows == 0
    assert bench.parse_args(["prefill-indexer", "--chunk", "64", "--start", "0", "--check-rows", "8"]).check_rows == 8
    with pytest.raises(SystemExit):
        bench.parse_args(["prefill-indexer", "--chunk", "64", "--start", "0", "--check-rows", "-1"])
    vals = torch.arange(40, dtype=torch.float32).repeat(4, 1)   # row: 0 .. 39, the top 4 are 36 .. 39
    vals[1, 10] = 36.0                                          # row 1: column 10 ties the 4th largest
    bounds = torch.tensor([40, 40, 40, 2])
    picks = torch.full((4, 4), -1, dtype=torch.int32)
    picks[0] = torch.tensor([36, 37, 38, 39])
    picks[1] = torch.tensor([10, 37, 38, 39])                    # the tie's other column: exact up to ties
    picks[2] = torch.tensor([35, 37, 38, 39])                    # 35 is below the 4th: overlap 3 / 4
    picks[3, :2] = torch.tensor([0, 1])                          # bound 2: k = 2
    r = bench.prefill_indexer_check(torch, vals, bounds, picks, 4, 4)
    assert r["rows"] == 4 and r["rows_exact_up_to_ties"] == 3 and r["k"] == 4
    # row 1's overlap is 1 or 3 / 4 as torch.topk breaks the tie; the tie-aware count does not depend on it
    assert r["min_overlap"] == 0.75 and r["mean_overlap"] in ((1 + 1 + 0.75 + 1) / 4, (1 + 0.75 + 0.75 + 1) / 4)
    one = bench.prefill_indexer_check(torch, vals, bounds, picks, 4, 1, first_row=100)
    assert one["rows"] == 1 and one["first_row"] == 100 and one["rows_exact_up_to_ties"] == 1


def test_prefill_indexer_several_cases_write_json_lines(tmp_path, monkeypatch) -> None:
    """Several --start and --part values: one result a (start, part), starts outer, as a JSON list in --out."""
    import json
    import types
    fake_torch = types.SimpleNamespace(device=lambda name: name, cuda=types.SimpleNamespace(empty_cache=lambda: None))
    fake_timing = types.SimpleNamespace(
        l2_flush=lambda size: (lambda: None), graph_capture=lambda call: types.SimpleNamespace(replay=call),
        time_calls=lambda fn, n, before: [1.0e-6] * n, runtime_versions=lambda: {"torch": "stand-in"},
        samples_us=lambda samples: {"p50_us": 1.0, "samples_us": [1.0] * len(samples)})
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "dist_timing", fake_timing)
    seen = []
    monkeypatch.setattr(bench, "prefill_indexer_call",
                        lambda a, torch, dev: seen.append((a.start, a.part, a.layout["width"])) or (lambda: None))
    out = tmp_path / "res.json"
    assert bench.main(["prefill-indexer", "--chunk", "64", "--start", "0,128", "--part", "logits,topk",
                       "--samples", "2", "--warmup", "0", "--out", str(out)]) == 0
    rows = json.loads(out.read_text())
    assert seen == [(0, "logits", 32), (0, "topk", 32), (128, "logits", 96), (128, "topk", 96)]
    assert [(r["case"], r["part"], r["layout"]["width"]) for r in rows] == [
        ("r2-c64-s0", "logits", 32), ("r2-c64-s0", "topk", 32), ("r2-c64-s128", "logits", 96),
        ("r2-c64-s128", "topk", 96)]
    assert rows[0]["kernel"] == "aiter paged_mxfp4_mqa_logits + top_k_per_row_decode (logits)"
    assert rows[0]["subcommand"] == "prefill-indexer" and "starts" not in rows[0] and "layouts" not in rows[0]


def test_aiter_private_dirs_link_the_image_modules(tmp_path, monkeypatch) -> None:
    """With --cache-dir, aiter's JIT dir is DIR/aiter-jit (symlinks to the package's prebuilt *.so) and FlyDSL's runtime
    cache DIR/flydsl-runtime (empty), so nothing is written beside the (read-only) package."""
    pkg = tmp_path / "site" / "aiter"
    (pkg / "jit" / "flydsl_cache" / "k").mkdir(parents=True)
    (pkg / "__init__.py").write_text("raise RuntimeError('aiter must not be imported')\n")
    (pkg / "jit" / "module_topk_plain.so").write_bytes(b"so")
    (pkg / "jit" / "core.py").write_text("")
    (pkg / "jit" / "flydsl_cache" / "k" / "x.bin").write_bytes(b"k")
    monkeypatch.syspath_prepend(str(tmp_path / "site"))
    env = bench.aiter_private_dirs(str(tmp_path / "cache"))
    own = tmp_path / "cache" / "aiter-jit"
    assert env == {"AITER_JIT_DIR": str(own), "FLYDSL_RUNTIME_CACHE_DIR": str(tmp_path / "cache" / "flydsl-runtime")}
    assert sorted(p.name for p in own.iterdir()) == ["module_topk_plain.so"]
    assert (own / "module_topk_plain.so").is_symlink() and (own / "module_topk_plain.so").read_bytes() == b"so"
    assert list((tmp_path / "cache" / "flydsl-runtime").iterdir()) == []
    assert bench.aiter_private_dirs(str(tmp_path / "cache")) == env and bench.aiter_private_dirs(None) == {}
    # an image runtime without the include shim on CPATH gets one below the cache dir
    rootfs = tmp_path / "rootfs"
    (rootfs / "usr" / "include" / "x86_64-linux-gnu" / "python3.14").mkdir(parents=True)
    (rootfs / "usr" / "include" / "x86_64-linux-gnu" / "python3.14" / "pyconfig.h").write_text("")
    monkeypatch.setenv("RT_ROOTFS", str(rootfs))
    monkeypatch.setenv("CPATH", "/x")
    env2 = bench.aiter_private_dirs(str(tmp_path / "cache"))
    shim = tmp_path / "cache" / "include-shim"
    assert env2["CPATH"] == f"{shim}:/x"
    assert (shim / "x86_64-linux-gnu" / "python3.14" / "pyconfig.h").is_file()
    monkeypatch.setenv("CPATH", f"{shim}:/x")
    assert "CPATH" not in bench.aiter_private_dirs(str(tmp_path / "cache"))


def test_sparse_mla_prefill_layout_and_case() -> None:
    a = bench.parse_args(["sparse-mla-prefill", "--requests", "100000:2048"])
    assert (a.ratio, a.window, a.topk, a.block, a.pool_gib, a.seed) == (2, 128, 512, 64, 2.5, 7201)
    L = a.layout
    assert L["tokens"] == 2048 and L["requests"] == 1
    assert L["swa_rows"] == [math.ceil((127 + 2048) / 64) * 64]
    assert L["history_rows"] == [math.ceil(102048 // 2 / 64) * 64]
    assert L["main_indices"] == 2048 * 128 and L["extra_indices"] == 2048 * 512
    assert bench.describe(a)["case"] == "p2-t2048-n1" and bench.describe(a)["requests"] == "100000:2048"
    short = bench.mla_prefill_layout([(0, 130)], 1, 128, 512, 64)
    assert short["main_indices"] == sum(min(p + 1, 128) for p in range(130))
    assert short["extra_indices"] == sum(min(p + 1, 512) for p in range(130))
    assert bench.mla_prefill_layout([(5, 3)], 0, 128, 512, 64)["extra_indices"] == 0
    shared = bench.parse_args(["sparse-mla-prefill", "--requests", "0:130", "--ratio", "1", "--selection", "shared"])
    assert shared.layout["extra_indices"] == 130 * 1 and bench.describe(shared)["case"] == "p1-t130-n1-shared"
    qbf16 = bench.parse_args(["sparse-mla-prefill", "--requests", "0:130", "--q-dtype", "bf16"])
    assert bench.describe(qbf16)["case"] == "p2-t130-n1-qbf16" and a.q_dtype == "fp8"


def test_sparse_mla_prefill_refusals() -> None:
    for argv in (["sparse-mla-prefill", "--requests", "1:0"], ["sparse-mla-prefill", "--requests", "x"],
                 ["sparse-mla-prefill", "--requests", "100000:2048", "--pool-gib", "0.01"]):
        with pytest.raises(SystemExit):
            bench.parse_args(argv)


def test_sparse_mla_prefill_main_gives_aiter_its_dirs_and_records_it(tmp_path, monkeypatch) -> None:
    """sparse-mla-prefill imports aiter too: with --cache-dir it gets aiter_private_dirs' variables before the call,
    one JSON object (the case and the layout), and the runtime names aiter's version."""
    import json
    import types
    fake_torch = types.SimpleNamespace(device=lambda name: name, cuda=types.SimpleNamespace(empty_cache=lambda: None))
    fake_timing = types.SimpleNamespace(
        l2_flush=lambda size: (lambda: None), graph_capture=lambda call: types.SimpleNamespace(replay=call),
        time_calls=lambda fn, n, before: [1.0e-6] * n, runtime_versions=lambda: {"torch": "stand-in"},
        samples_us=lambda samples: {"p50_us": 1.0, "samples_us": [1.0] * len(samples)})
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "dist_timing", fake_timing)
    dirs, seen = [], []
    monkeypatch.setattr(bench, "aiter_private_dirs", lambda d: dirs.append(d) or {"AITER_JIT_DIR": str(tmp_path / "j")})
    monkeypatch.setattr(bench, "sparse_mla_prefill_call",
                        lambda a, torch, dev: seen.append((os.environ.get("AITER_JIT_DIR"), a.layout["tokens"]))
                        or (lambda: None))
    monkeypatch.delenv("AITER_JIT_DIR", raising=False)
    out = tmp_path / "res.json"
    assert bench.main(["sparse-mla-prefill", "--requests", "0:130,64:2", "--samples", "2", "--warmup", "0",
                       "--cache-dir", str(tmp_path / "cache"), "--out", str(out)]) == 0
    res = json.loads(out.read_text())
    assert dirs == [str(tmp_path / "cache")] and seen == [(str(tmp_path / "j"), 132)]
    assert res["case"] == "p2-t132-n2" and res["requests"] == "0:130,64:2" and "aiter" in res["runtime"]
    assert res["kernel"] == "aiter.ops.triton.attention.sparse_mla.sparse_mla_fwd (fp8 dots)"


def test_wo_a_served_route_and_atoms() -> None:
    # The wo_a-only route: the amd_kernels grouped GEMM with its MXFP8 epilogue at 1-1,024 rows, AITER's batched GEMM
    # (BF16) and wo_b's input quantize above
    assert bench.wo_a_served(1) == bench.wo_a_served(450) == bench.wo_a_served(1024) == "grouped-mxfp8"
    assert bench.wo_a_served(1025) == bench.wo_a_served(22408) == "aiter-bmm+out-quant"
    assert bench.wo_a_atoms("served", 600) == ["grouped-mxfp8"]
    assert bench.wo_a_atoms("input-quant+aiter-bmm+out-quant", 22408) == ["input-quant", "aiter-bmm", "out-quant"]
    assert bench.wo_a_atoms("input-quant+grouped-mxfp8", 384) == ["input-quant", "grouped-mxfp8"]
    with pytest.raises(ValueError):
        bench.wo_a_atoms("grouped-mxfp8", 1025)
    with pytest.raises(ValueError):
        bench.wo_a_atoms("out-quant+aiter-bmm", 64)
    with pytest.raises(ValueError):
        bench.wo_a_parts("grouped-fp8")


def test_wo_a_parse_cases_and_layout() -> None:
    a = bench.parse_args(["wo-a", "--rows", "384,22408", "--part", "served,aiter-bmm", "--timing", "graph,eager",
                          "--check"])
    assert [(c["rows"], c["part"], c["timing_mode"]) for c in a.cases] == [
        (384, "served", "graph"), (384, "served", "eager"), (384, "aiter-bmm", "graph"), (384, "aiter-bmm", "eager"),
        (22408, "served", "graph"), (22408, "served", "eager"), (22408, "aiter-bmm", "graph"),
        (22408, "aiter-bmm", "eager")]
    assert (a.samples, a.warmup, a.seed, a.flush_mib, a.reference_check) == (30, 5, 7401, 512, True)
    assert (a.rows, a.part, a.timing_mode, a.atoms) == (384, "served", "graph", ["grouped-mxfp8"])
    assert bench.case_name(a) == "w384-served-graph"
    d = bench.describe(a)
    assert d["atoms"] == ["grouped-mxfp8"] and d["subcommand"] == "wo-a" and d["layout"]["rows"] == 384
    with pytest.raises(SystemExit):
        bench.parse_args(["wo-a", "--rows", "2048", "--part", "grouped-mxfp8"])
    with pytest.raises(SystemExit):
        bench.parse_args(["wo-a", "--rows", "64", "--timing", "replay"])
    L = bench.wo_a_layout(451)
    # 2 x M x 8 x 4,096 x 1,024 FLOPs; 40 layers at M = 451 is r1-parts' 1.21 TFLOP a decode-only pass
    assert L["flops"] == 2 * 451 * 8 * 4096 * 1024 and math.isclose(40 * L["flops"] / 1e12, 1.21, abs_tol=0.005)
    assert L["weight_bytes_bf16"] == 2 * 8 * 1024 * 4096 == 67108864
    assert L["weight_bytes_fp8"] == 8 * 1024 * 4096 + 8 * 1024 * 4096 // 1024 == 33587200
    assert L["bytes_bf16"] == 67108864 + 2 * 451 * 32768 + 2 * 451 * 8192
    assert L["bytes_fp8"] == 33587200 + 451 * 32768 * 33 // 32 + 451 * 8192 * 33 // 32
    mem = L["bytes_bf16"] / 8e12 * 1e6
    assert math.isclose(L["bound_bf16_us"], max(mem, L["flops"] / 2516e12 * 1e6))
    assert math.isclose(L["bound_bf16_achievable_us"], max(mem / 0.79, L["flops"] / 2516e12 * 1e6))
    assert L["bound_bf16_term"] == "hbm" and bench.wo_a_layout(31083)["bound_bf16_term"] == "matrix"


def test_o_proj_decode_cases_and_exclusions() -> None:
    a = bench.parse_args(["o-proj", "--rows", "768,769,786,804"])
    assert [c["rows"] for c in a.cases] == [768, 769, 786, 804]
    assert (a.seed, a.samples, a.warmup, a.flush_mib, a.device_time) == (7401, 30, 5, 512, "off")
    assert bench.describe(a)["case"] == "o-proj-m768"
    assert a.layout["flops"] == 2 * 768 * (8 * 1024 * 4096 + 5120 * 8192)
    assert a.layout["attention_codes"] == [768, 32768] and a.layout["attention_scales"] == [768, 1024]
    assert a.layout["wo_a_scales"] == [8, 32, 128] and a.layout["wo_b_block_scales"] == [160, 256]
    for args in ("0", "1", "64", "768,1025", "769 --part served", "786 --entry aiter", "804 --no-check"):
        with pytest.raises(SystemExit):
            bench.parse_args(["o-proj", "--rows", *args.split()])


@pytest.mark.parametrize("m,block,expected", [
    *[(m, None, ["grouped-mxfp8", "aiter"]) for m in (65, 720, 738, 756, 768)],
    *[(m, None, ["grouped-bf16", "mxfp8_e4m3_quantize_shuffled", "decode"]) for m in (769, 786, 804, 1024)],
    (786, "dense", ["grouped-mxfp8", "aiter"]), (804, "prepare", ["grouped-mxfp8", "aiter"]),
    (786, "grouped", ["aiter-bmm", "out-quant", "aiter"]),
    (768, "runtime", None), (786, "bf16", None), (768, "tuning", None), (786, "scales", None),
    (786, "width", None),
    (768, "dtype", None), (804, "strides", None), (804, "row", None), (804, "output", None),
])
def test_o_proj_caller(monkeypatch, m, block, expected) -> None:
    """Use tensor metadata only. The blocker gets attention codes, the linear gets the grouped result."""
    torch = pytest.importorskip("torch")
    fp8, bf16 = torch.float8_e4m3fn, torch.bfloat16
    calls, queries = [], []

    def tensor(rows, cols, dtype=fp8):
        return torch.empty((rows, cols), device="meta", dtype=dtype)

    x = tensor(m, 32768, bf16 if block == "dtype" else fp8)
    if block == "strides":
        x = tensor(32768, m).T
    xs = tensor(m, 1023 if block == "scales" else 1024, torch.uint8)
    wa, wa_sh = tensor(8192, 4096), tensor(8192, 4096)
    sa = tensor(256, 128, torch.uint8).view(8, 32, 128)
    wb, wb_sh, sb = tensor(5120, 8192), tensor(5120, 8192), tensor(160, 256, torch.uint8)
    codes, scales = tensor(m, 8192), tensor(m, 256, torch.uint8)
    z = tensor(m, 32768 if block == "width" else 8192, bf16)
    monkeypatch.setattr(bench, "wo_a_inputs", lambda *args: (None, x, xs, wa, wa_sh, sa))
    monkeypatch.setattr(bench, "mxfp8_block32_weight", lambda *args: (wb, sb))

    class Handle:
        def __init__(self, name):
            self.name = name

        def blocker(self, arg, scale=None):
            assert arg is x and scale is (None if self.name == "dense" else xs)
            queries.append(self.name)
            return "declined" if block == self.name else None

        def __call__(self, arg, scale=None):
            if self.name == "dense":
                assert arg is z and scale is None
                calls.append("dense")
                return tensor(m, 5120, fp8 if block == "output" else bf16)
            assert arg is x and scale is xs
            calls.append(self.name)
            return (codes, scales) if self.name == "grouped" else z

    def prepare(w, s, groups, mxfp8_out=True):
        assert w is wa_sh and s is sa and groups == 8
        return Handle("grouped" if mxfp8_out else "bf16")

    def linear(w, s, weight_preshuffled, max_num_tokens):
        assert w is wb and s is sb and weight_preshuffled is wb_sh and max_num_tokens == 1024
        return "unavailable" if block == "prepare" else Handle("dense")

    def aiter(c, w, cs, ws, dtype, out):
        assert c is codes and w is wb_sh and dtype == bf16 and out.shape == (m, 5120)
        assert cs.dtype == ws.dtype == torch.float8_e8m0fnu and cs.shape == (m, 256) and ws.shape == (160, 256)
        calls.append("aiter")

    def bmm(c, w, cs, ws, dtype):
        assert c.shape == (m, 8, 4096) and w.shape == (8, 1024, 4096)
        assert cs.shape == (m, 8, 128) and ws is sa and dtype == bf16
        calls.append("bmm")
        return z.view(m, 8, 1024)

    def quant(t):
        assert t.shape == (m, 8192) and t.dtype == bf16
        calls.append("quant")
        return codes, scales

    def shuffle(w, layout):
        assert w is wb and layout == (16, 16)
        return wb_sh

    _stub_module(monkeypatch, "amd_kernels.gemm", available=lambda: block != "runtime",
                 prepare_mxfp8_grouped_gemm=prepare, prepare_mxfp8_linear=linear)
    _stub_module(monkeypatch, "amd_kernels.gemm.mxfp8_common", reference=None)
    _stub_module(monkeypatch, "amd_kernels.gemm.mxfp8_grouped_g8_n1024_k4096", reference=None)
    row = ("common", 1024, True, ("other" if block == "row" else "decode", 128))
    _stub_module(monkeypatch, "amd_kernels.gemm.mxfp8_n5120_k8192", kernel=types_ns(
        LINEAR=[row], row=lambda table, m: table[0], common_config=lambda fields: types_ns(tile_m=fields[1])))
    _stub_module(monkeypatch, "aiter", gemm_a8w8_blockscale_bpreshuffle=aiter)
    _stub_module(monkeypatch, "aiter.ops.shuffle", shuffle_weight=shuffle)
    _stub_module(monkeypatch, "aiter.ops.gemm_op_a8w8", get_mxscale_bpreshuffle_config=lambda *args: {"row": 1})
    _stub_module(monkeypatch, "aiter.ops.batched_gemm_op_a8w8", batched_gemm_a8w8_mxscale_bpreshuffle=bmm,
                 lookup_mxscale_bmm_config=lambda *args, **kw: None if block == "tuning" else {"row": 1})
    _stub_module(monkeypatch, "vllm.model_executor.layers.quantization.utils.mxfp8_utils", mxfp8_e4m3_quantize=quant)
    monkeypatch.setattr(torch, "Generator", lambda device: types_ns(manual_seed=lambda seed: seed))
    a = bench.parse_args(["o-proj", "--rows", str(m)])
    if expected is None:
        with pytest.raises(ValueError, match="o-proj:"):
            bench.build_call(a, torch, "meta")[0]()
        return
    run, check, record = bench.build_call(a, torch, "meta")
    assert callable(check) and calls == [] and record["atoms"] == expected
    intermediate, out = run()
    assert out.shape == (m, 5120) and out.dtype == bf16
    if block == "grouped":
        assert queries == ["grouped"] and calls == ["bmm", "quant", "aiter"]
        assert record["wo_a_blocker"] == "declined"
    elif expected[-1] == "aiter":
        assert queries == (["grouped", "dense"] if block == "dense" else ["grouped"])
        assert calls == ["grouped", "aiter"] and intermediate[0] is codes
        assert record["wo_b_blocker"] == {"dense": "declined", "prepare": "unavailable", None: "not queried"}[block]
    else:
        assert queries == ["grouped", "dense", "bf16"] and calls == ["bf16", "dense"] and intermediate is z
        padded = 1024 if m == 1024 else 896
        assert record["shuffled_codes"] == [padded, 8192] and record["shuffled_scales"] == [padded, 256]


@pytest.mark.parametrize("codes", [True, False])
def test_o_proj_check_uses_independent_chain(codes) -> None:
    torch = pytest.importorskip("torch")
    x, weight, scales = torch.tensor([[1., 2.]]), torch.tensor([[1., 3.]]), torch.ones(1, 1)

    def product(t, w, s):
        assert s.shape == (32, 1)
        return t @ w.T

    ref = types_ns(COS_MIN=0.99999, REL_L2_MAX=1e-3, QUANT_REL_L2_MAX=5e-3,
                   grouped_gemm_reference=lambda c, e, w, s: c, quantize_mxfp8=lambda t: (t, scales),
                   dequantize_mxfp8=lambda c, e: c, mxfp8_linear_reference=product,
                   mxfp8_gemm_reference=lambda c, e, w, s: product(c, w, s))

    def check(t, result):
        return bench.o_proj_check(ref, ref, x, scales, weight, scales, weight, scales,
                                  (t, scales) if codes else t, torch.tensor([[result]]))
    assert check(x, 7.)["ok"]
    wrong = check(x * 2, 14.)
    assert not wrong["ok"] and wrong["wo_b"]["ok"] and wrong["composed"]["max_abs"] == 7.
    assert not check(x, 8.)["wo_b"]["ok"]


def test_o_proj_failed_stage_never_reaches_capture(monkeypatch) -> None:
    a = bench.parse_args(["o-proj", "--rows", "786", "--warmup", "0"])
    timing = types_ns(l2_flush=lambda size: None, graph_capture=lambda call: pytest.fail("timed a failed case"))
    torch = types_ns(cuda=types_ns(synchronize=lambda: None))
    monkeypatch.setattr(bench, "o_proj_call", lambda *args: (lambda: None, lambda out: {"ok": False}, {"atoms": []}))
    result = bench.time_one(a, torch, None, timing)
    assert result["check"] == {"ok": False} and result["timing"].startswith("not timed")
    assert "samples_us" not in result and "p50_us" not in result


def test_wo_a_main_checks_then_times_each_case_eager_or_replayed(tmp_path, monkeypatch) -> None:
    """main() over wo-a's cases (rows outer, parts, timings inner) on the one timing path: --check runs the builder's
    check on one call after the warmup, --timing eager times the call itself instead of a graph replay."""
    import json
    import types
    fake_torch = types.SimpleNamespace(device=lambda name: name, cuda=types.SimpleNamespace(
        empty_cache=lambda: None, synchronize=lambda: None))
    captured = []
    fake_timing = types.SimpleNamespace(
        l2_flush=lambda size: (lambda: None),
        graph_capture=lambda call: captured.append(call) or types.SimpleNamespace(replay=call),
        time_calls=lambda fn, n, before: [1.0e-6] * n, runtime_versions=lambda: {"torch": "stand-in"},
        samples_us=lambda samples: {"p50_us": 1.0, "samples_us": [1.0] * len(samples)})
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "dist_timing", fake_timing)
    monkeypatch.setattr(bench, "aiter_private_dirs", lambda d: {})
    seen = []

    def builder(a, torch, dev):
        seen.append((a.rows, a.part, a.timing_mode, a.layout["rows"]))
        return (lambda: "out"), ((lambda out: {"got": out}) if a.reference_check else None), {}
    monkeypatch.setattr(bench, "wo_a_call", builder)
    out = tmp_path / "res.json"
    assert bench.main(["wo-a", "--rows", "64,2048", "--part", "served", "--timing", "graph,eager", "--check",
                       "--samples", "2", "--warmup", "1", "--out", str(out)]) == 0
    rows = json.loads(out.read_text())
    assert seen == [(64, "served", "graph", 64), (64, "served", "eager", 64), (2048, "served", "graph", 2048),
                    (2048, "served", "eager", 2048)]
    assert [r["case"] for r in rows] == ["w64-served-graph", "w64-served-eager", "w2048-served-graph",
                                         "w2048-served-eager"]
    assert all(r["check"] == {"got": "out"} for r in rows) and len(captured) == 2
    assert rows[1]["timing"].startswith("eager calls") and rows[0]["timing"].startswith("graph replay")
    assert rows[2]["kernel"] == "vLLM wo_a: aiter-bmm + out-quant" and rows[2]["atoms"] == ["aiter-bmm", "out-quant"]
    assert all(k not in rows[0] for k in ("cases", "rows_list", "parts", "timings", "layouts"))
    assert bench.main(["wo-a", "--rows", "64", "--samples", "1", "--warmup", "0", "--out", str(out)]) == 0
    assert json.loads(out.read_text())["check"] is None


def test_dense_gemm_parses_rows_and_sizes_the_dep8_projections() -> None:
    a = bench.parse_args(["dense-gemm", "--n", "32768", "--k", "1280", "--rows", "384,600,31083"])
    assert (a.entry, a.check_rows, a.samples, a.warmup, a.seed, a.flush_mib) == ("aiter", 1024, 30, 5, 7401, 512)
    assert a.rows_list == [384, 600, 31083] and a.rows == 384
    L = {c["rows"]: c["layout"] for c in a.cases}[600]
    assert L == bench.dense_gemm_layout(600, 32768, 1280) and L["rows"] == 600
    assert L["weight_bytes"] == 32768 * 1280 + 1024 * 40
    assert L["activation_bytes"] == 600 * 1280 + 600 * 40 and L["out_bytes"] == 2 * 600 * 32768
    assert L["flops"] == 2 * 600 * 32768 * 1280 and L["weight_scale_shape"] == [1024, 40]
    assert bench.case_name(a) == "aiter-m384-n32768-k1280"
    d = bench.describe(a)
    assert d["subcommand"] == "dense-gemm" and d["case"] == "aiter-m384-n32768-k1280"
    assert "gemm_a8w8_blockscale_bpreshuffle" in d["kernel"] and "rows_list" not in d and "layouts" not in d
    a = bench.parse_args(["dense-gemm", "--n", "1792", "--k", "5120", "--rows", "450", "--entry", "akr-linear"])
    assert bench.case_name(a) == "akr-linear-m450-n1792-k5120" and "mxfp8_linear" in bench.describe(a)["kernel"]


def test_router_parses_parts_and_sizes_the_gate() -> None:
    a = bench.parse_args(["router", "--rows", "450,22408", "--part", "gemm"])
    assert (a.part, a.seed, a.rows_list) == ("gemm", 7501, [450, 22408])
    assert a.cases[0]["layout"] == a.layout == {"rows": 450, "n": 384, "k": 5120, "weight_bytes": 2 * 384 * 5120,
                              "activation_bytes": 2 * 450 * 5120, "out_bytes": 4 * 450 * 384,
                              "bytes": 2 * 384 * 5120 + 2 * 450 * 5120 + 4 * 450 * 384,
                              "flops": 2 * 450 * 384 * 5120}
    assert bench.case_name(a) == "router-gemm-m450"
    assert bench.parse_args(["router", "--rows", "64"]).part == "both"


def test_router_route_parts_parse_size_and_name() -> None:
    """topk, prompt-topk and remap: one case a row count, the route's sizes, router-<part>-m<M>, --dump kept off
    the result's arguments."""
    a = bench.parse_args(["router", "--rows", "450,22408", "--part", "topk", "--dump", "/d"])
    assert [c["rows"] for c in a.cases] == [450, 22408] and a.dump == "/d"
    assert a.layout == {"rows": 450, "experts": 384, "top_k": 6, "logits_bytes": 4 * 450 * 384,
                        "out_bytes": 8 * 450 * 6, "bytes": 4 * 450 * 384 + 4 * 384 + 8 * 450 * 6}
    assert bench.case_name(a) == "router-topk-m450" and "dump" not in bench.describe(a)
    assert "top-6 launch" in bench.describe(a)["kernel"]
    r = bench.parse_args(["router", "--rows", "768", "--part", "remap"])
    assert r.layout == {"rows": 768, "experts": 384, "top_k": 6, "slots": 416, "ids_bytes": 4 * 768 * 6,
                        "bytes": 8 * 768 * 6}
    assert "_remap_kernel" in bench.describe(r)["kernel"]
    p = bench.parse_args(["router", "--rows", "32768", "--part", "prompt-topk"])
    assert bench.case_name(p) == "router-prompt-topk-m32768" and "topkGatingSoftplusSqrt" in bench.describe(p)["kernel"]


def test_remap_plan_places_every_expert_and_32_replicas() -> None:
    plan = bench.remap_plan(384, 32, 7501)
    assert len(plan) == 416 and sorted(set(plan)) == list(range(384))
    assert sum(plan.count(e) == 2 for e in range(384)) == 32
    assert plan == bench.remap_plan(384, 32, 7501) and plan != bench.remap_plan(384, 32, 7502)


def test_topk_contract_picks_the_largest_biased_scores() -> None:
    torch = pytest.importorskip("torch")
    logits = torch.tensor([[0.0, 1.0, 2.0, 30.0, 2.0], [5.0, 5.0, 5.0, 5.0, 5.0]])
    bias = torch.zeros(5)
    ids, weights = bench.topk_contract(torch, logits, bias, 2, 1.5)
    assert ids.tolist() == [[3, 2], [0, 1]]  # 30 is past softplus's threshold; ties go to the lower id
    s = torch.nn.functional.softplus(torch.tensor(2.0)).sqrt()
    expect = torch.tensor([30.0 ** 0.5, float(s)])
    assert torch.allclose(weights[0], expect / expect.sum() * 1.5)
    assert torch.allclose(weights[1], torch.tensor([0.75, 0.75]))


@pytest.mark.parametrize("argv", [
    ["dense-gemm", "--n", "1800", "--k", "5120", "--rows", "450"],
    ["dense-gemm", "--n", "1792", "--k", "5120", "--rows", "0"],
    ["dense-gemm", "--n", "1792", "--k", "5120", "--rows", "450", "--entry", "torch"],
    ["dense-gemm", "--n", "1792", "--k", "5120", "--rows", "450", "--check-rows", "0"],
    ["router", "--rows", "450", "--part", "top6"],
    ["router", "--rows", "450", "--part", "gemm", "--dump", "d"],
])
def test_dense_gemm_and_router_refuse_bad_arguments(argv) -> None:
    with pytest.raises(SystemExit):
        bench.parse_args(argv)


def test_dense_gemm_and_router_main_record_the_check_and_the_aiter_row(tmp_path, monkeypatch) -> None:
    """dense-gemm and router on the one timing path: each --rows count a case, the builder's check (run once after
    the warmup) in "check" and its record (dense-gemm's aiter_row, akr_blocker) beside it; the fields
    decode_floor.py --gemm-measured reads (subcommand, entry or part, n, k, rows, layout, samples_us) are there."""
    import json
    import types
    fake_torch = types.SimpleNamespace(device=lambda name: name, cuda=types.SimpleNamespace(
        empty_cache=lambda: None, synchronize=lambda: None))
    fake_timing = types.SimpleNamespace(
        l2_flush=lambda size: (lambda: None), graph_capture=lambda call: types.SimpleNamespace(replay=call),
        time_calls=lambda fn, n, before: [1.0e-6] * n, runtime_versions=lambda: {"torch": "stand-in"},
        samples_us=lambda samples: {"p50_us": 1.0, "samples_us": [1.0] * len(samples)})
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "dist_timing", fake_timing)
    dirs = []
    monkeypatch.setattr(bench, "aiter_private_dirs", lambda d: dirs.append(d) or {})
    monkeypatch.setattr(bench, "dense_gemm_call", lambda a, torch, dev: (
        (lambda: a.rows), (lambda out: {"rows_seen": out}), {"aiter_row": {"kernelName": "k"}, "akr_blocker": None}))
    monkeypatch.setattr(bench, "router_call", lambda a, torch, dev: (
        (lambda: None), (lambda out: {"ids_rows_equal": a.rows}), {}))
    out = tmp_path / "res.json"
    assert bench.main(["dense-gemm", "--n", "1792", "--k", "5120", "--rows", "450,600", "--samples", "2",
                       "--flush-mib", "256", "--out", str(out)]) == 0
    rows = json.loads(out.read_text())
    assert [(r["case"], r["rows"], r["check"], r["aiter_row"]) for r in rows] == [
        ("aiter-m450-n1792-k5120", 450, {"rows_seen": 450}, {"kernelName": "k"}),
        ("aiter-m600-n1792-k5120", 600, {"rows_seen": 600}, {"kernelName": "k"})]
    assert (rows[0]["subcommand"], rows[0]["entry"], rows[0]["n"], rows[0]["k"], rows[0]["flush_mib"]) == (
        "dense-gemm", "aiter", 1792, 5120, 256) and rows[1]["layout"]["rows"] == 600 and "rows_list" not in rows[0]
    assert bench.main(["router", "--rows", "64", "--part", "gemm", "--samples", "2", "--out", str(out)]) == 0
    r = json.loads(out.read_text())
    assert (r["case"], r["check"], r["layout"]["n"], r["layout"]["k"]) == ("router-gemm-m64", {"ids_rows_equal": 64},
                                                                           384, 5120)
    assert r["kernel"].startswith("amd_kernels.moe router_sqrtsoftplus_top6_h5120_e384") and dirs == [None, None]


def test_mhc_cases_layout_and_refusals() -> None:
    a = bench.parse_args(["mhc", "--rows", "384,450,22408"])
    assert a.seed == 7401 and a.quant and a.reference_check
    # the seam serves at most 4,096 rows: 22,408 runs on aiter's mega_mhc only
    assert [(c["rows"], c["mhc_path"]) for c in a.cases] == [(384, "seam"), (384, "mega"), (450, "seam"),
                                                             (450, "mega"), (22408, "mega")]
    assert a.cases[-1]["layout"] == bench.mhc_layout(22408, True) and (a.rows, a.mhc_path) == (384, "seam")
    streams, row = 450 * 4 * 5120 * 2, 450 * 5120 * 2
    fixed = 24 * 4 * 5120 * 4 + 450 * 24 * 4 * 2
    assert bench.mhc_layout(450, True)["fused_bytes"] == 2 * streams + 2 * row + 450 * 5120 + 450 * 160 + fixed
    assert bench.mhc_layout(450, False)["fused_bytes"] == 2 * streams + 2 * row + fixed
    vars(a).update(a.cases[-1])
    assert bench.case_name(a) == "mega-m22408"
    d = bench.describe(a)
    assert d["kernel"] == "aiter.ops.mega_mhc.mega_mhc" and d["case"] == "mega-m22408"
    assert d["rows"] == 22408 and all(k not in d for k in ("cases", "rows_list", "paths"))
    b = bench.parse_args(["mhc", "--rows", "504", "--path", "seam", "--no-quant", "--no-check"])
    assert [(c["rows"], c["mhc_path"]) for c in b.cases] == [(504, "seam")] and not b.quant
    assert not b.reference_check
    assert bench.case_name(b) == "seam-m504-bf16"
    for argv in (["mhc", "--rows", "5000", "--path", "seam"], ["mhc", "--rows", "450", "--path", "fused"],
                 ["mhc", "--rows", "0"]):
        with pytest.raises(SystemExit):
            bench.parse_args(argv)


def test_mhc_main_checks_unless_no_check_and_records_the_kernarg_setting(tmp_path, monkeypatch) -> None:
    """mhc on the one timing path: rows outer, paths inner (seam left out above 4,096 rows), the reference check
    on one call after the warmup unless --no-check, and HIP_FORCE_DEV_KERNARG in the runtime record."""
    import json
    import types
    fake_torch = types.SimpleNamespace(device=lambda name: name, cuda=types.SimpleNamespace(
        empty_cache=lambda: None, synchronize=lambda: None))
    fake_timing = types.SimpleNamespace(
        l2_flush=lambda size: (lambda: None), graph_capture=lambda call: types.SimpleNamespace(replay=call),
        time_calls=lambda fn, n, before: [1.0e-6] * n, runtime_versions=lambda: {"torch": "stand-in"},
        samples_us=lambda samples: {"p50_us": 1.0, "samples_us": [1.0] * len(samples)})
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "dist_timing", fake_timing)
    monkeypatch.setattr(bench, "aiter_private_dirs", lambda d: {})
    monkeypatch.setenv("HIP_FORCE_DEV_KERNARG", "1")
    monkeypatch.setattr(bench, "mhc_call", lambda a, torch, dev: (
        (lambda: (a.rows, a.mhc_path)), ((lambda out: {"passed": True, "out": list(out)}) if a.reference_check
                                         else None), {}))
    out = tmp_path / "res.json"
    assert bench.main(["mhc", "--rows", "450,5000", "--samples", "2", "--flush-mib", "256", "--out", str(out)]) == 0
    rows = json.loads(out.read_text())
    assert [(r["case"], r["rows"], r["check"]["out"]) for r in rows] == [
        ("seam-m450", 450, [450, "seam"]), ("mega-m450", 450, [450, "mega"]), ("mega-m5000", 5000, [5000, "mega"])]
    assert rows[0]["kernel"] == "amd_kernels.norm.mhc_post_pre_rmsnorm"
    assert rows[0]["runtime"]["HIP_FORCE_DEV_KERNARG"] == "1"
    assert rows[2]["layout"] == bench.mhc_layout(5000, True) and rows[0]["flush_mib"] == 256
    assert bench.main(["mhc", "--rows", "64", "--path", "mega", "--no-check", "--samples", "1", "--out", str(out)]) == 0
    assert json.loads(out.read_text())["check"] is None


def _kernel_event(name, ts, dur, grid=(1, 1, 1)):
    return {"ph": "X", "cat": "kernel", "name": name, "ts": ts, "dur": dur,
            "args": {} if grid is None else {"grid": list(grid)}}


def test_device_summary_splits_replays_at_the_flush_and_sums_their_kernels() -> None:
    """DEVICE_TIME_RULE: the flush's kernels (name and grid) start each replay; kernel_sum adds a replay's kernel
    durations, span runs from its first start to its last end; CPU events and kernels before the first flush are
    not a replay's; a same-named kernel with another grid is the replay's own."""
    flush = ("fill", (65536, 1, 1))
    trace = {"traceEvents": [
        {"ph": "X", "cat": "cpu_op", "name": "aten::zero_", "ts": 0.0, "dur": 50.0},
        _kernel_event("warm", 1.0, 2.0),
        _kernel_event("fill", 10.0, 40.0, flush[1]), _kernel_event("gemm", 60.0, 8.0),
        _kernel_event("topk", 70.0, 4.0), _kernel_event("fill", 75.0, 1.0, (1, 1, 1)),
        _kernel_event("fill", 100.0, 40.0, flush[1]), _kernel_event("gemm", 150.0, 10.0),
        _kernel_event("topk", 161.0, 5.0)]}
    kernels = bench.trace_kernels(trace)
    assert [k["name"] for k in kernels] == ["warm", "fill", "gemm", "topk", "fill", "fill", "gemm", "topk"]
    assert kernels[1]["grid"] == (65536, 1, 1) and bench.kernel_signature(kernels[1]) == flush
    d = bench.device_summary(kernels, {flush}, 2)
    assert "error" not in d and d["kernels_before_first_flush"] == 1 and d["flush_kernels"] == ["fill"]
    assert d["kernel_sum"]["samples_us"] == [13.0, 15.0] and d["kernel_sum"]["p50_us"] == 15.0
    assert d["span"]["samples_us"] == [16.0, 16.0]
    rows = {r["name"]: r for r in d["kernels"]}
    assert rows["gemm"]["launches_per_sample"] == 1.0 and (rows["gemm"]["min_us"], rows["gemm"]["max_us"]) == (8.0,
                                                                                                             10.0)
    assert rows["fill"]["launches_per_sample"] == 0.5 and [r["name"] for r in d["kernels"]][0] == "gemm"
    # a replay count that does not match, an empty replay, no flush signature: "error", no timings
    assert "error" in bench.device_summary(kernels, {flush}, 3) and "kernel_sum" not in bench.device_summary(
        kernels, {flush}, 3)
    assert "error" in bench.device_summary(kernels[:2] + kernels[5:6], {flush}, 2)
    assert "error" in bench.device_summary(kernels, set(), 2)
    assert bench.trace_kernels([_kernel_event("k", 3.0, 1.0, grid=None)])[0]["grid"] is None


def test_device_time_mode_records_device_beside_the_events(tmp_path, monkeypatch) -> None:
    """--device-time profiler (default off) adds "device" (device_times on the same replay and flush, as many
    samples) to each case's result beside the event samples; off adds nothing."""
    import json
    import types
    fake_torch = types.SimpleNamespace(device=lambda name: name, cuda=types.SimpleNamespace(
        empty_cache=lambda: None, synchronize=lambda: None))
    fake_timing = types.SimpleNamespace(
        l2_flush=lambda size: (lambda: None), graph_capture=lambda call: types.SimpleNamespace(replay=call),
        time_calls=lambda fn, n, before: [1.0e-6] * n, runtime_versions=lambda: {"torch": "stand-in"},
        samples_us=lambda samples: {"p50_us": 1.0, "samples_us": [1.0] * len(samples)})
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "dist_timing", fake_timing)
    monkeypatch.setattr(bench, "aiter_private_dirs", lambda d: {})
    monkeypatch.setattr(bench, "router_call", lambda a, torch, dev: ((lambda: None), (lambda out: {}), {}))
    seen = []
    monkeypatch.setattr(bench, "device_times", lambda torch, replay, flush, n: seen.append(n) or {"kernel_sum": n})
    assert bench.parse_args(["router", "--rows", "64"]).device_time == "off"
    out = tmp_path / "res.json"
    assert bench.main(["router", "--rows", "64,470", "--part", "gemm", "--samples", "4", "--device-time", "profiler",
                       "--out", str(out)]) == 0
    rows = json.loads(out.read_text())
    assert seen == [4, 4] and [r["device"] for r in rows] == [{"kernel_sum": 4}] * 2
    assert rows[0]["device_time"] == "profiler" and rows[0]["p50_us"] == 1.0
    assert bench.main(["router", "--rows", "64", "--part", "gemm", "--samples", "2", "--out", str(out)]) == 0
    assert "device" not in json.loads(out.read_text()) and seen == [4, 4]
    with pytest.raises(SystemExit):
        bench.parse_args(["router", "--rows", "64", "--device-time", "rocprof"])
    # a profiler that fails leaves the case's event samples and says why in "device"
    def broken(torch, replay, flush, n):
        raise RuntimeError("no kineto")
    monkeypatch.setattr(bench, "device_times", broken)
    assert bench.main(["router", "--rows", "64", "--part", "gemm", "--samples", "2", "--device-time", "profiler",
                       "--out", str(out)]) == 0
    r = json.loads(out.read_text())
    assert r["device"]["error"] == "RuntimeError: no kineto" and r["p50_us"] == 1.0


def test_vllm_topk_rule_follows_the_images_topk() -> None:
    """VLLM_TOPK_RULE, as image fa6a0f2b's _topk / _vllm_topk: aiter from 128 rows (or k >= 2048) when the logits are
    k wide, vLLM's op below 128 rows at k < 2048 or on logits narrower than k; step_rows decides in place of rows."""
    assert bench.vllm_topk_kernel(128, 4096, 512) == "aiter" and bench.vllm_topk_kernel(127, 4096, 512) == "vllm"
    assert bench.vllm_topk_kernel(1, 4096, 2048) == "aiter" and bench.vllm_topk_kernel(4096, 511, 512) == "vllm"
    assert bench.vllm_topk_kernel(1, 2047, 2048) == "vllm"
    assert bench.vllm_topk_kernel(16, 4096, 512, step_rows=128) == "aiter"
    assert bench.vllm_topk_kernel(200, 4096, 512, step_rows=100) == "vllm"
    assert "rows < 128 and k < 2048" in bench.VLLM_TOPK_RULE


def test_load_vllm_ops_guards_vllm_c_and_loads_the_stable_ops(monkeypatch) -> None:
    """vllm._C is imported as vLLM's platform does (an ImportError is passed over: image fa6a0f2b has no vllm._C);
    vllm._C_stable_libtorch, which registers torch.ops._C.top_k_per_row_decode, is always loaded."""
    import types
    pkg = types.ModuleType("vllm")
    pkg.__path__ = []
    monkeypatch.setitem(sys.modules, "vllm", pkg)
    monkeypatch.setitem(sys.modules, "vllm._C", None)            # import vllm._C raises ImportError
    monkeypatch.setitem(sys.modules, "vllm._C_stable_libtorch", types.ModuleType("vllm._C_stable_libtorch"))
    assert bench.load_vllm_ops() == ["vllm._C_stable_libtorch"]
    monkeypatch.setitem(sys.modules, "vllm._C", types.ModuleType("vllm._C"))
    assert bench.load_vllm_ops() == ["vllm._C", "vllm._C_stable_libtorch"]
    monkeypatch.setitem(sys.modules, "vllm._C_stable_libtorch", None)
    with pytest.raises(ImportError):
        bench.load_vllm_ops()


def test_router_remap_refuses_an_image_without_akr_eplb(tmp_path) -> None:
    """router --part remap needs vllm/models/deepseek_v41/amd/akr_eplb.py (image 656af39d only): without it the bench
    exits 2 with a message naming the image that has it, before torch is imported, and no traceback."""
    site = tmp_path / "site"
    amd = site / "vllm" / "models" / "deepseek_v41" / "amd"
    amd.mkdir(parents=True)
    (site / "vllm" / "__init__.py").write_text("raise RuntimeError('vllm must not be imported')\n")
    env = dict(os.environ, PYTHONPATH=str(site))
    cmd = [sys.executable, str(HERE / "amd_kernels_bench.py"), "router", "--rows", "64", "--part", "remap"]
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    assert r.returncode == 2 and "Traceback" not in r.stderr, r.stderr
    assert "akr_eplb.py is absent" in r.stderr and "656af39d430c792ffaf5d3131f27b5f86667408ade313780a33b09b5968d0961" \
        in r.stderr and "eplb_map_and_record" in r.stderr and r.stdout == ""
    # present: no refusal (the GPU part is not run here)
    (amd / "akr_eplb.py").write_text("")
    probe = ("import sys; sys.path.insert(0, %r); import amd_kernels_bench as b; print(b.remap_refusal())" % str(HERE))
    out = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, env=env, check=True)
    assert out.stdout.strip() == "None"
    # other router parts never look for it
    assert bench.parse_args(["router", "--rows", "64", "--part", "topk"]).part == "topk"


def test_akr_linear_blocker_asks_each_images_signature() -> None:
    """dense-gemm's akr_blocker: image fa6a0f2b's row blocker _rows_blocker(m, n, k, dtype, prequant) (its
    mxfp8_linear_blocker takes tensors), else image 656af39d's mxfp8_linear_blocker(m, n, k, dtype, prequant)."""
    import types
    seen = []
    new = types.SimpleNamespace(_rows_blocker=lambda *args: seen.append(("rows", args)) or None,
                                mxfp8_linear_blocker=lambda x, w, s, *rest, **kw: x.shape)
    assert bench.akr_linear_blocker(new, 450, 1792, 5120, "bf16", True) is None
    assert seen == [("rows", (450, 1792, 5120, "bf16", True))]
    old = types.SimpleNamespace(mxfp8_linear_blocker=lambda *args: f"declined {args}")
    got = bench.akr_linear_blocker(old, 2048, 1792, 5120, "bf16", False)
    assert got == "declined (2048, 1792, 5120, 'bf16', False)"


def test_sparse_mla_contexts_list_sizes_each_request(tmp_path) -> None:
    """--contexts-list: one context a request (sets --requests): per-request history rows and per-row window and
    selected rows, totals over the live rows; a list of equal contexts has the uniform call's totals; the case
    name adds the mean context; an earlier command's JSON has no contexts_list key."""
    a = bench.parse_args(["sparse-mla", "--contexts-list", "100,196608,1000"])
    L = a.layout
    assert a.requests == 3 and a.context is None and L["contexts"] == [100, 196608, 1000]
    assert L["history_rows"] == [64, 98304, 512] and L["extra_cache_pages"] == (64 + 98304 + 512) // 64
    assert L["window_rows_per_row"][0] == [95, 96, 97, 98, 99, 100] and L["window_rows_per_row"][1] == [128] * 6
    assert L["selected_rows_per_row"][0] == [47, 48, 48, 49, 49, 50] and L["selected_rows_per_row"][2] == [
        min((p + 1) // 2, 512) for p in range(994, 1000)]
    assert L["main_indices"] == sum(range(95, 101)) + 6 * 128 + 6 * 128
    assert L["extra_indices"] == sum([47, 48, 48, 49, 49, 50]) + 6 * 512 + sum([497, 498, 498, 499, 499, 500])
    assert L["extra_cache_bytes"] == (64 + 98304 + 512) * 512 and L["main_cache_pages"] == 3 * 256 // 64
    assert bench.case_name(a) == "r2-l18-q18-cmean65902"
    d = bench.describe(a)
    assert d["contexts_list"] == [100, 196608, 1000] and d["requests"] == 3
    # equal contexts: the uniform call's sizes; live rows count the requests in order
    u = bench.parse_args(["sparse-mla", "--requests", "4", "--context", "5000", "--live-rows", "20"]).layout
    v = bench.parse_args(["sparse-mla", "--contexts-list", "5000,5000,5000,5000", "--live-rows", "20"]).layout
    for key in ("rows", "live_rows", "main_cache_pages", "extra_cache_pages", "main_indices", "extra_indices",
                "q_bytes", "main_cache_bytes", "extra_cache_bytes"):
        assert u[key] == v[key], key
    assert v["history_rows"] == [u["history_rows"]] * 4 and "contexts" not in u
    f = tmp_path / "ctx.json"
    f.write_text("[300, 400]")
    assert bench.parse_args(["sparse-mla", "--contexts-list", str(f), "--ratio", "0"]).layout["history_rows"] == [0, 0]
    assert "contexts_list" not in bench.describe(bench.parse_args(["sparse-mla"]))
    for argv in (["--contexts-list", "5"], ["--contexts-list", "100", "--context", "100"], ["--contexts-list", ""]):
        with pytest.raises(SystemExit):
            bench.parse_args(["sparse-mla", *argv])


def _stub_module(monkeypatch, name, **attrs):
    import types
    parts = name.split(".")
    for i in range(1, len(parts) + 1):
        mod_name = ".".join(parts[:i])
        mod = sys.modules.get(mod_name)
        if not isinstance(mod, types.ModuleType) or getattr(mod, "_stub", False) is False:
            mod = types.ModuleType(mod_name)
            mod.__path__ = []
            mod._stub = True
            monkeypatch.setitem(sys.modules, mod_name, mod)
        if i > 1:
            setattr(sys.modules[".".join(parts[:i - 1])], parts[i - 1], mod)
    for key, value in attrs.items():
        setattr(sys.modules[name], key, value)


def test_sparse_mla_call_builds_per_request_lists_on_cpu(monkeypatch) -> None:
    """sparse_mla_call on the CPU with a stand-in kernel: --contexts-list gives each row its request's positions and
    compressed rows at its request's offset; equal contexts build the uniform call's tensors exactly."""
    torch = pytest.importorskip("torch")
    seen = []
    _stub_module(monkeypatch, "amd_kernels.attention", sparse_mla_decode=lambda *args: seen.append(args))
    dev = torch.device("cpu")
    a = bench.parse_args(["sparse-mla", "--contexts-list", "300,700", "--live-rows", "11", "--launched-rows", "16"])
    bench.sparse_mla_call(a, torch, dev)()
    (q, main_cache, main_indptr, main_indices, extra_cache, extra_indptr, extra_indices, sink, scale, qs, ks, pos,
     cos_sin, codes, scales) = seen[-1]
    assert q.shape[0] == 16 and pos[:11].tolist() == [294, 295, 296, 297, 298, 299, 694, 695, 696, 697, 698]
    assert pos[11:].tolist() == [0] * 5 and cos_sin.shape == (700, 64)   # rows past the 11 live ones: empty
    assert int(main_indptr[-1]) == a.layout["main_indices"] and int(extra_indptr[-1]) == a.layout["extra_indices"]
    # request 1's compressed rows start after request 0's history_rows (192 = 300 // 2 page aligned)
    first1 = int(extra_indptr[6])
    assert a.layout["history_rows"] == [192, 384] and int(extra_indices[first1]) == 192
    assert int(extra_indices[:first1].max()) < 192 and int(extra_indices.max()) < 192 + 384
    assert extra_cache.shape[0] == (192 + 384) // 64
    u = bench.parse_args(["sparse-mla", "--requests", "2", "--context", "700"])
    v = bench.parse_args(["sparse-mla", "--contexts-list", "700,700"])
    bench.sparse_mla_call(u, torch, dev)()
    bench.sparse_mla_call(v, torch, dev)()
    for x, y in zip(seen[-2][:13], seen[-1][:13]):   # the inputs (the last two are the outputs, torch.empty)
        if isinstance(x, torch.Tensor):
            assert torch.equal(x.view(torch.uint8) if x.dtype == torch.float8_e4m3fn else x,
                               y.view(torch.uint8) if y.dtype == torch.float8_e4m3fn else y)
        else:
            assert x == y


def test_prefill_step_chunks_follow_vllms_split() -> None:
    """prefill_step_chunks is image fa6a0f2b's split_prefill_chunks: requests join a chunk while its rows fit the
    logits budget at its widest context; a request too wide is cut on its rows; one request reproduces the
    one-request layout's launches."""
    reqs = [(1000, 100), (2000, 200), (300000, 8192), (10, 30)]
    chunks = bench.prefill_step_chunks(reqs, 2, 512)
    # 512 MiB at width 154,096 is 871 rows: request 2 alone, in 10 launches; requests 0-1 and 3 each fit one launch
    assert chunks[0] == {"requests": [0, 2], "rows": [0, 300], "width": 1100}
    assert [c["rows"] for c in chunks[1:3]] == [[300, 1171], [1171, 2042]] and chunks[1]["requests"] == [2, 3]
    assert len(chunks) == 1 + 10 + 1 and chunks[-1] == {"requests": [3, 4], "rows": [8492, 8522], "width": 20}
    one = bench.indexer_prefill_step_layout([(294912, 8192)], 2, 64)
    ref = bench.indexer_prefill_layout(8192, 294912, 2, 64)
    assert one["launches"] == ref["launches"] == 10 and one["keys_scored"] == ref["keys_scored"]
    assert one["widths"] == [ref["width"]] and one["pages"] == [ref["pages"]]
    assert {c["rows"][1] - c["rows"][0] for c in one["chunks"][:-1]} == {ref["rows_per_launch"]}
    assert one["chunks"][0]["topk"] == "aiter" and "gather_launches" not in one


def test_prefill_consumer_gathers_wide_chunks_and_joins_cut_requests() -> None:
    """--consumer: a chunk at least 1.5 pools (24,576 columns) wide gathers; its request's rows join again across
    the chunks that cut it and go out at most gather_rows a launch (512 MiB // (4 x 16,384) = 8,192); narrower
    chunks stay dense (masked); --gather off gathers none; _compact_topk's kernel by rows."""
    reqs = [(67328, 8192), (24832, 8192), (238080, 8192), (0, 2711)]
    L = bench.indexer_prefill_step_layout(reqs, 2, 64, consumer=True)
    assert (L["pool_cols"], L["gather_min_width"], L["gather_rows"]) == (16384, 24576.0, 8192)
    assert L["widths"] == [37760, 16512, 123136, 1355]
    assert [c["gather"] for c in L["chunks"]] == [True] * 3 + [False] * 2 + [True] * 8 + [False]
    assert L["gather_launches"] == [{"request": 0, "rows": [0, 8192], "topk": "aiter+remap"},
                                    {"request": 2, "rows": [16384, 24576], "topk": "aiter+remap"}]
    assert L["launches"] == 3 + 2
    small = bench.indexer_prefill_step_layout([(60000, 300)], 2, 64, consumer=True, logits_mb=1)
    assert small["gather_rows"] == 16 and [g["rows"] for g in small["gather_launches"]][:2] == [[0, 16], [16, 32]]
    assert small["gather_launches"][0]["topk"] == "vllm-remap" and len(small["gather_launches"]) == 19
    off = bench.indexer_prefill_step_layout(reqs, 2, 64, consumer=True, gather="off")
    assert not any(c["gather"] for c in off["chunks"]) and off["gather_launches"] == [] and off["launches"] == 14
    assert bench.compact_topk_kernel(127, 16384, 512) == "vllm-remap"
    assert bench.compact_topk_kernel(128, 16384, 512) == "aiter+remap"
    assert bench.compact_topk_kernel(64, 16384, 1024) == "vllm+remap"


def test_prefill_indexer_requests_and_consumer_parse_and_name() -> None:
    """--requests (a step) and --consumer parse into one case a part (consumer with --chunk/--start: a start and a
    part each); the case names say so; earlier commands' JSON has none of the new keys; refusals."""
    a = bench.parse_args(["prefill-indexer", "--requests", "67328:8192,0:2711", "--part", "logits,both"])
    assert [(c["part"], c["start"]) for c in a.cases] == [("logits", None), ("both", None)]
    assert bench.case_name(a) == "r2-t10903-n2" and a.layout["requests"] == 2
    d = bench.describe(a)
    assert d["requests"] == "67328:8192,0:2711" and "consumer" not in d and "layouts" not in d
    assert d["kernel"] == "aiter paged_mxfp4_mqa_logits + top_k_per_row_decode (logits)"
    c = bench.parse_args(["prefill-indexer", "--chunk", "8192", "--start", "0,57344", "--consumer"])
    assert [(x["start"], x["part"]) for x in c.cases] == [(0, "both"), (57344, "both")]
    assert bench.case_name(c) == "r2-c8192-s0-consumer" and "_compact_topk" in bench.describe(c)["kernel"]
    assert c.layouts[57344]["gather_launches"] == [{"request": 0, "rows": [0, 8192], "topk": "aiter+remap"}]
    p = bench.parse_args(["prefill-indexer", "--chunk", "8192", "--start", "57344", "--consumer", "--part", "pool"])
    assert p.parts == ["pool"]
    n = bench.parse_args(["prefill-indexer", "--requests", "100:50", "--consumer", "--gather", "off"])
    assert bench.case_name(n) == "r2-t50-n1-consumer-nogather" and bench.describe(n)["gather"] == "off"
    old = bench.describe(bench.parse_args(["prefill-indexer", "--chunk", "64", "--start", "0"]))
    assert not {"requests", "consumer", "gather"} & set(old) and old["case"] == "r2-c64-s0"
    for argv in (["--chunk", "64"], ["--start", "0"], ["--requests", "0:64", "--chunk", "64"],
                 ["--requests", "0:64", "--start", "0"], ["--requests", "0:64", "--consumer", "--source"],
                 ["--requests", "0:64", "--gather", "off"], ["--requests", "0:64", "--part", "pool"],
                 ["--requests", "0:64", "--consumer", "--part", "pool"],
                 ["--requests", "0:64", "--check-rows", "4"], ["--requests", "0:1"], ["--chunk", "0", "--start", "4",
                                                                                     "--consumer"], []):
        with pytest.raises(SystemExit):
            bench.parse_args(["prefill-indexer", *argv])


def test_prefill_indexer_step_call_launches_as_vllm_on_cpu(monkeypatch) -> None:
    """prefill_indexer_step_call with stand-ins for aiter and vLLM on the CPU: each dense chunk one varlen launch
    with its requests' query_start_loc, contexts and block-table rows, its logits view [rows, width] and its rows'
    bounds, the consumer's mask before its select; each gather launch its pool from the request's candidates, one
    [1, rows] launch over the pool columns and _compact_topk; part pool builds the pools alone."""
    torch = pytest.importorskip("torch")
    calls = []

    def logits(q, qs, kv, w, ctx, bt, width, **kw):
        calls.append(("logits", tuple(q.shape), ctx.tolist(), bt.shape[0], width, tuple(kw["out_logits"].shape),
                      kw["row_ends"].tolist()[:2], None if "query_start_loc" not in kw else
                      kw["query_start_loc"].tolist(), kw.get("use_gather", False)))

    def pool(cand, ends, bt, kv, heads, dim, block):
        calls.append(("pool", tuple(cand.shape), tuple(bt.shape), block))
        return {"slots": cand, "positions": cand, "block": block}, ends

    _stub_module(monkeypatch, "aiter.ops.triton.attention.pa_mqa_logits_mxfp4", paged_mxfp4_mqa_logits=logits,
                 build_candidate_gather=pool)
    _stub_module(monkeypatch, "aiter.ops.triton.attention", pa_mqa_logits_mxfp4=sys.modules[
        "aiter.ops.triton.attention.pa_mqa_logits_mxfp4"])
    _stub_module(monkeypatch, "aiter.ops.topk", top_k_per_row_decode=lambda x, *r, **k: calls.append(
        ("aiter-topk", tuple(x.shape))))
    _stub_module(monkeypatch, "vllm._C_stable_libtorch")
    monkeypatch.setitem(sys.modules, "vllm._C", None)
    _stub_module(monkeypatch, "vllm.model_executor.kernels.attention.dsa.candidate_blocks",
                 apply_candidate_mask=lambda x, ks, ke, c, b: calls.append(("mask", tuple(x.shape), tuple(c.shape))))
    _stub_module(monkeypatch, "vllm.v1.attention.ops.rocm_paged_mxfp4_indexer",
                 _compact_topk=lambda x, ends, out, pos, b: calls.append(("compact", tuple(x.shape), tuple(out.shape))))
    vtopk = []
    monkeypatch.setattr(torch.ops, "_C", types_ns(top_k_per_row_decode=lambda x, *r: vtopk.append(tuple(x.shape))),
                        raising=False)
    dev = torch.device("cpu")
    a = bench.parse_args(["prefill-indexer", "--requests", "60000:20,100:30,40:10", "--consumer", "--logits-mb", "1"])
    a.layout["chunks"]  # requests 1 and 2 share a chunk; request 0 (width 30,010) gathers
    bench.prefill_indexer_call(a, torch, dev)()
    dense = [x for x in calls if x[0] == "logits" and not x[-1]]
    assert dense == [("logits", (40, 32, 64), [65, 25], 2, 65, (40, 65), [50, 51], [0, 30, 40], False)]
    assert ("mask", (40, 65), (40, 2048)) in calls and vtopk == [(40, 65)]
    assert ("pool", (16, 2048), (16, 469), 8) in calls and ("pool", (4, 2048), (4, 469), 8) in calls
    gathered = [x for x in calls if x[0] == "logits" and x[-1]]
    assert gathered[0][1] == (1, 16, 32, 64) and gathered[0][4] == 16384 and gathered[0][5] == (16, 16384)
    assert [x for x in calls if x[0] == "compact"] == [("compact", (16, 16384), (16, 512)),
                                                       ("compact", (4, 16384), (4, 512))]
    calls.clear()
    vars(a).update(part="pool")
    bench.prefill_indexer_call(a, torch, dev)()
    assert [x[0] for x in calls] == ["pool", "pool"]


def types_ns(**kw):
    import types
    return types.SimpleNamespace(**kw)


def test_indexer_ragged_is_the_routes_call(monkeypatch) -> None:
    """--ragged (dense, source, consumer; at most 768 rows, the route's): the call akr_indexer._run_decode makes, the
    ragged slot lists over the index block table and, dense and source, the shared [1024, cols] block maxima; the
    entry names it; earlier commands' JSON has no ragged key."""
    torch = pytest.importorskip("torch")
    a = bench.parse_args(["indexer", "--mode", "source", "--entries", "98304", "--max-ctx", "524288", "--ragged",
                          "--requests", "90"])
    assert bench.describe(a)["kernel"] == "amd_kernels.indexer.indexer_mxfp4_h32_d128_top512 (source, ragged)"
    assert "ragged" not in bench.describe(bench.parse_args(["indexer", "--mode", "dense", "--entries", "64",
                                                            "--max-ctx", "64"]))
    for argv in (["--mode", "walk", "--ragged"], ["--mode", "dense", "--ragged", "--requests", "129"]):
        with pytest.raises(SystemExit):
            bench.parse_args(["indexer", "--entries", "64", "--max-ctx", "64", *argv])
    seen = []

    def random_inputs(lengths, next_n, page, dev, seed=0):
        n, rows = len(lengths), len(lengths) * next_n
        return (torch.zeros(rows, 32, 64, dtype=torch.uint8), torch.zeros(rows, 32, 4, dtype=torch.uint8),
                torch.zeros(rows, 32), torch.zeros(8, page, 68, dtype=torch.uint8),
                torch.zeros(n, 8, dtype=torch.int32), torch.ones(rows, dtype=torch.int32))
    _stub_module(monkeypatch, "amd_kernels.indexer.indexer_mxfp4_h32_d128_top512", host=None,
                 indexer_block_scores=None, random_inputs=random_inputs,
                 indexer_topk=lambda *args, **kw: seen.append(("topk", kw)),
                 indexer_candidate_topk=lambda *args, **kw: seen.append(("cand", kw)))
    _stub_module(monkeypatch, "amd_kernels.indexer", mxfp4_indexer_ragged=lambda **f: f,
                 mxfp4_indexer_scores_cols=lambda max_ctx: None if max_ctx <= 16384 else 65600)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    bench.indexer_call(a, torch, torch.device("cpu"))()
    kind, kw = seen[-1]
    r = kw["ragged"]
    assert kind == "topk" and kw["candidates_out"].shape == (540, 2048) and kw["scores"].shape == (1024, 65600)
    assert r["slots"].shape == (540 * 512,) and r["indptr"].shape == (541,) and r["lens"].shape == (540,)
    assert r["is_valid"].tolist() == [1] * 540 and r["slot_block_table"].shape == (90, 8) and r["slot_block_size"] == 64
    c = bench.parse_args(["indexer", "--mode", "consumer", "--entries", "4096", "--max-ctx", "8192", "--ragged",
                          "--requests", "4"])
    seen.clear()
    bench.indexer_call(c, torch, torch.device("cpu"))()
    assert [k for k, _ in seen] == ["topk", "cand"] and "ragged" not in seen[0][1]
    assert set(seen[1][1]) == {"next_n", "max_ctx", "ragged"}


def test_sparse_mla_prefill_store_mxfp8_is_the_served_epilogue(monkeypatch) -> None:
    """--store mxfp8: the call passes inv_rope_positions (each query's position), a [max position, 64] FP32 table and
    out_mxfp8 (E4M3 [T, 32768], E8M0 [T, 1024]) in place of out; the case and entry say so; the default call and
    JSON are unchanged."""
    torch = pytest.importorskip("torch")
    seen = []
    _stub_module(monkeypatch, "aiter.ops.triton.attention.sparse_mla",
                 sparse_mla_fwd=lambda *args, **kw: seen.append(kw))
    a = bench.parse_args(["sparse-mla-prefill", "--requests", "100:3,7:2", "--store", "mxfp8", "--pool-gib", "0.01"])
    assert bench.case_name(a) == "p2-t5-n2-mxfp8" and bench.describe(a)["store"] == "mxfp8"
    assert bench.describe(a)["kernel"].endswith("(fp8 dots, inverse RoPE + MXFP8 store)")
    bench.sparse_mla_prefill_call(a, torch, torch.device("cpu"))()
    kw = seen[-1]
    assert kw["out"] is None and kw["inv_rope_positions"].tolist() == [100, 101, 102, 7, 8]
    assert kw["inv_rope_cos_sin_cache"].shape == (103, 64) and kw["inv_rope_cos_sin_cache"].dtype == torch.float32
    codes, scales = kw["out_mxfp8"]
    assert codes.shape == (5, 32768) and codes.dtype == torch.float8_e4m3fn and scales.shape == (5, 1024)
    b = bench.parse_args(["sparse-mla-prefill", "--requests", "100:3", "--pool-gib", "0.01"])
    bench.sparse_mla_prefill_call(b, torch, torch.device("cpu"))()
    assert seen[-1]["out"].shape == (3, 64, 512) and "out_mxfp8" not in seen[-1]
    d = bench.describe(b)
    assert "store" not in d and d["case"] == "p2-t3-n1" and d["kernel"].endswith("(fp8 dots)")


def test_every_subcommand_help_states_the_images_route() -> None:
    """Each subcommand's --help describes what image fa6a0f2b serves at DEP8 C=1024 and what the bench times (the
    module docstring's table, served_route); the docstring no longer names image 656af39d's akr_kernels.py routes."""
    for name in bench.SUBCOMMANDS:
        text = bench.served_route(name)
        assert "Timed:" in text, name
        h = subprocess.run([sys.executable, str(HERE / "amd_kernels_bench.py"), name, "--help"], capture_output=True,
                           text=True)
        assert h.returncode == 0 and "Image fa6a0f2b at DEP8 C=1024" in h.stdout and "Timed:" in h.stdout, name
    assert "remap needs image 656af39d's akr_eplb.py" in bench.served_route("router")
    assert "_gather_prefill" in bench.served_route("prefill-indexer")
    assert "akr_kernels.py" not in bench.__doc__.replace("akr_kernels.py, akr_config.py and", "")
    with pytest.raises(KeyError):
        bench.served_route("nothing")


# SHA-256 of describe() in insertion order. The first wo-a case is from 55143fd9 before o-proj, the others
# from d70cec7e before the image fa6a0f2b changes.
EARLIER_RESULT_HEADS = [
    ("41c7c3973b4505809dfe64b8028d3dfaa963f122cf23f378472035b3e8a3bda8",
     "wo-a --rows 1,720,738,756,768,769,786,804,1024,1025"),
    ("9a15051ef7c9a2b347aa948c3b147d9581d29baf7cb76757d5fd7e4edca6721d",
     "sparse-mla"),
    ("4ab96ef571990e89102bc8d541361edf905438bb2c9254c98ba930c5a52fb882",
     "sparse-mla --requests 90 --live-rows 539 --launched-rows 676"),
    ("418180aab47ab81b18d826fbaf8afde3394dbe646ed6f104e1d7675211442553",
     "sparse-mla --requests 43 --live-rows 256 --launched-rows 256 --ratio 0"),
    ("a68612b47e3a1eaf0b009c0785c758933de66c0e734db2996c364046f787a196",
     "sparse-mla-prefill --requests 100000:2048"),
    ("a96267eb50ca5d2e79879a5c9fb7bc9e95914fecc36d673d051a7afd37616315",
     "sparse-mla-prefill --requests 60000:4096,140000:4096 --selection shared --q-dtype bf16"),
    ("6d0185a422578e7b168108c5bc463e6c0178380526f33412bdc66e7e9e878816",
     "indexer --mode consumer --entries 196608 --max-ctx 1048576"),
    ("00401b81be91775932b90a665bde574449128534ba85a11ac1012af65a3e7fcf",
     "indexer --mode walk --entries-list 100,700,64 --max-ctx 524288 --page-entries 128"),
    ("05f0cd63c7237e169edc9ec06852d8c43886ac11e5896564183e305e4e8faba0",
     "prefill-indexer --chunk 8192 --start 294912"),
    ("f4b3b8ae4f7e82520ad82fc0d31641343919f3a55c455dcb44dbd35aaee1573e",
     "prefill-indexer --chunk 2048 --start 0,73728 --ratio 1 --source --part logits,topk"),
    ("e647f3cd409359c45fdd51445bddf5474876479ce65e8d33f2c9da998361d241",
     "prefill-indexer --chunk 64 --start 0 --check-rows 8"),
    ("27caa9ccf1b63008b2fdd431ecaf85b50cf30910f4dfe6cdcb312639f7d3d26f",
     "wo-a --rows 384,22408 --part served,aiter-bmm --timing graph,eager --check"),
    ("9593fd3f7c6c6b8e635e799742da1ad089302943679df6ab6873dbeba8446129",
     "dense-gemm --n 32768 --k 1280 --rows 384,600,31083"),
    ("b96db49dd7830ad0e7dbeb9e840f2c872ac57e13ba5a5d208ab560be84ed60dd",
     "dense-gemm --n 1792 --k 5120 --rows 450 --entry akr-linear"),
    ("06dc86d6522646824cc3b37849a95037fbcc8c304eaf7f2dafa5332da59864ed",
     "router --rows 450,22408 --part gemm"),
    ("90c6414a66b50b891a8429a7a5f1a6113cb602a3cd8a6e2bedc7e478fcd87af5",
     "router --rows 450 --part topk --dump /d"),
    ("65d40610e33e7585fbb01978e76dc6ed2e3977d970d8b2f931a040131589a368",
     "router --rows 768 --part remap"),
    ("422814d6d74067c3c5d04244d67c067761dc9397374e68ad855e80f90bc38ceb",
     "mhc --rows 384,450,22408"),
    ("9a175f2ab96b1500dd039dc67a8bc4522dc191108b6914eb9b921b5ba94eac82",
     "mhc --rows 504 --path seam --no-quant --no-check"),
]


@pytest.mark.parametrize("digest,command", EARLIER_RESULT_HEADS)
def test_earlier_commands_result_heads_are_unchanged(digest, command) -> None:
    import hashlib
    import json
    a = bench.parse_args(command.split())
    heads = []
    for case in a.cases:
        vars(a).update(case)
        heads.append(bench.describe(a))
    assert hashlib.sha256(json.dumps(heads).encode()).hexdigest() == digest


def test_sparse_mla_one_context_call_is_the_earlier_formula(monkeypatch) -> None:
    """With one --context, sparse_mla_call's positions are (context - Q + q) a row and request r's compressed rows sit
    at r x history_rows, as before --contexts-list."""
    torch = pytest.importorskip("torch")
    seen = []
    _stub_module(monkeypatch, "amd_kernels.attention", sparse_mla_decode=lambda *args: seen.append(args))
    a = bench.parse_args(["sparse-mla", "--requests", "5", "--context", "2000", "--live-rows", "27",
                          "--launched-rows", "32"])
    bench.sparse_mla_call(a, torch, torch.device("cpu"))()
    args = seen[-1]
    pos, extra_indptr, extra_indices, cos_sin = args[11], args[5], args[6], args[12]
    want = (2000 - 6 + torch.arange(6)).repeat(5)
    want[27:] = 0
    assert torch.equal(pos[:30], want) and pos[30:].tolist() == [0, 0] and cos_sin.shape == (2000, 64)
    hist = a.layout["history_rows"]
    for r in range(5):
        lo = int(extra_indptr[6 * r])
        assert int(extra_indices[lo]) == r * hist   # spread_rows starts at row 0 of request r's field


def test_sparse_mla_check_flag_parses_and_keeps_earlier_heads():
    a = bench.parse_args(["sparse-mla", "--contexts-list", "100,196608,1000", "--check"])
    assert a.mla_check is True
    assert "mla_check" in bench.describe(a)
    assert "mla_check" not in bench.describe(bench.parse_args(["sparse-mla"]))
