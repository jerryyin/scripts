#!/usr/bin/env python3
"""Non-GPU unit tests for petit_layer.py (arguments, token list, limits, test-source extraction)."""

from __future__ import annotations

import copy
import csv
import inspect
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

import petit_layer

RANGE_COMPARE = Path(__file__).resolve().parents[2] / "numerics" / "range_compare.py"


def test_parse_requires_the_profile_and_tokens() -> None:
    a = petit_layer.parse_args(["--ts-src", "/ts", "--out", "o.json", "--profile", "any_profile", "--tokens", "1,6"])
    assert a.profile == "any_profile" and a.tokens == [1, 6] and a.mode == "both" and a.reps == 3
    assert a.routing == "test" and a.seed == 0 and a.active_ranks is None
    p = petit_layer.parse_args(["--ts-src", "/ts", "--out", "o.json", "--profile", "x", "--tokens", "1024",
                                "--active-ranks", "1"])
    assert p.tokens == [1024] and p.active_ranks == 1
    for missing in (["--profile", "x"], ["--tokens", "1"]):
        with pytest.raises(SystemExit):
            petit_layer.parse_args(["--ts-src", "/ts", "--out", "o.json", *missing])


@pytest.mark.parametrize("argv", [
    ["--tokens", "1025"],        # above Petit's per-rank capacity
    ["--tokens", "-1"],
    ["--marker-us", "5"],        # needs --stages
    ["--reps", "2"],
    ["--warmup", "0"],
    ["--mode", "neither"],
    ["--active-ranks", "0"],
])
def test_parse_rejects(argv) -> None:
    with pytest.raises(SystemExit):
        petit_layer.parse_args(["--ts-src", "/ts", "--out", "o.json", "--profile", "x", "--tokens", "1", *argv])


def test_check_tokens_cites_capacity() -> None:
    with pytest.raises(ValueError, match="max_tokens_per_rank=1024"):
        petit_layer.check_tokens([6, 2048])


def test_capacity_raises_token_limit_and_sets_plan() -> None:
    base = ["--ts-src", "/ts", "--out", "o.json", "--profile", "x"]
    p = petit_layer.parse_args([*base, "--tokens", "1024,2048,3072,4096", "--capacity", "4096"])
    assert p.tokens == [1024, 2048, 3072, 4096] and p.capacity == 4096
    assert petit_layer.parse_args([*base, "--tokens", "1024"]).capacity == 1024
    for bad in (["--tokens", "4097", "--capacity", "4096"], ["--tokens", "2048"],
                ["--tokens", "1", "--capacity", "1000"], ["--tokens", "1", "--capacity", "0"]):
        with pytest.raises(SystemExit):
            petit_layer.parse_args([*base, *bad])
    with pytest.raises(ValueError, match="max_tokens_per_rank=4096"):
        petit_layer.check_tokens([4097], 4096)
    assert petit_layer.apply_capacity({"a": 1}, 1024) == {"a": 1}  # default: plan unchanged
    assert petit_layer.apply_capacity({"a": 1}, 4096) == {"a": 1, "gluon_petit_max_tokens_per_rank": 4096}
    # From upstream #4071 on the plan carries persistent_max_num_tokens_per_gpu, which sizes the workspace.
    assert petit_layer.apply_capacity({"persistent_max_num_tokens_per_gpu": 65504}, 7808) == {
        "persistent_max_num_tokens_per_gpu": 7808}


SAMPLE = '''
    for case in cases:
        def refresh(step):
            x.copy_(step)

        def run():
            return kernel(x)

        refresh(0)
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=8e-3)
'''


def test_extract_closures_and_tolerance() -> None:
    text = petit_layer.extract_closures(SAMPLE)
    assert text.startswith("def refresh(step):") and "def run():" in text and "refresh(0)" not in text
    assert petit_layer.test_tolerance(SAMPLE) == {"atol": 2e-6, "rtol": 8e-3}


@pytest.mark.skipif(not os.environ.get("TS_SRC"), reason="needs $TS_SRC (TokenSpeed checkout)")
def test_extract_from_pinned_test() -> None:
    source = (Path(os.environ["TS_SRC"]) / petit_layer.TEST_REL).read_text()
    text = petit_layer.extract_closures(source)
    compile(text, "closures", "exec")
    assert "def refresh(step):" in text and "kernel_moe_apply(" in text
    assert petit_layer.test_tolerance(source) == {"atol": 2e-6, "rtol": 8e-3}


def _timing(v):
    one = {"median": v, "min": v, "max": v, "mean": v, "n": 3}
    return {"max_over_ranks_ms": one, "per_rank_ms": [one, one]}


def test_summary_table() -> None:
    record = {"results": [{
        "tokens_per_gpu": 6, "pass": True, "max_abs_err": 0.0, "max_rel_err": 0.0,
        "graph_equals_eager": True,
        "per_rank": [{"first_call": {"compiled": True}}, {"first_call": {"compiled": False}}],
        "timing_ms": {"eager": _timing(0.25), "graph": _timing(0.125)}}]}
    table = petit_layer.summary_table(record).splitlines()
    assert table[0].startswith("| tokens/GPU | candidate | launched | pass |") and "graph per-rank medians" in table[0]
    # results without candidate/launched (Petit's own choice, older JSON) read as "petit" and ""
    assert table[2] == ("| 6 | petit |  | PASS | 0 | 0 | True | 1/2 | 0.2500 [0.2500, 0.2500] | 0.2500 / 0.2500 "
                        "| 0.1250 [0.1250, 0.1250] | 0.1250 / 0.1250 |")


def _record(reps=(0.20, 0.21, 0.22)):
    one = lambda v: {"per_rank_median_ms": [v, v - 0.01, v, v], "max_over_ranks_median_ms": v,
                     "max_over_ranks_min_ms": v - 0.005, "max_over_ranks_max_ms": v + 0.01}
    timing = {"max_over_ranks_ms": {}, "per_rank_ms": [], "per_repetition": [one(v) for v in reps]}
    return {"args": {"routing": "test", "seed": 0, "iters": 50}, "world_size": 4,
            "profile": {"name": "dsv41_flash"},
            "tokenspeed": {"commit": "e" * 40, "test": {"sha256": "a" * 64}},
            # results written before --active-ranks existed have no active_ranks field
            "results": [{"tokens_per_gpu": 6, "pass": True, "timing_ms": {"graph": timing, "eager": timing}}]}


def test_rows_one_per_repetition_and_range_compare_reads_them(tmp_path) -> None:
    src = tmp_path / "petit.json"
    src.write_text(json.dumps(_record()))
    out = tmp_path / "rows.csv"
    assert petit_layer.main(["--rows", str(out), str(src)]) == 0
    rows = list(csv.DictReader(out.open()))
    assert len(rows) == 6 and {r["mode"] for r in rows} == {"graph", "eager"}
    assert [r["repetition"] for r in rows if r["mode"] == "graph"] == ["0", "1", "2"]
    assert rows[0]["active_ranks"] == "4" and rows[0]["tokens_per_gpu"] == "6"
    assert rows[0]["candidate"] == "petit" and rows[0]["launched"] == "" and rows[0]["layers"] == "1"
    summary = subprocess.run(
        [sys.executable, str(RANGE_COMPARE), "summarize", str(out), "--key", "profile,mode,tokens_per_gpu",
         "--metric", "max_over_ranks_median_ms", "--where", "mode=graph"],
        check=True, capture_output=True, text=True).stdout.splitlines()
    head = summary[0].split(",")
    row = dict(zip(head, summary[1].split(",")))
    assert row["max_over_ranks_median_ms_n"] == "3"
    assert float(row["max_over_ranks_median_ms_median"]) == 0.21
    assert (float(row["max_over_ranks_median_ms_min"]), float(row["max_over_ranks_median_ms_max"])) == (0.20, 0.22)


def test_parse_candidates_layers_weights_and_skew() -> None:
    base = ["--ts-src", "/ts", "--out", "o.json", "--profile", "x", "--tokens", "256"]
    a = petit_layer.parse_args(base)
    assert a.candidates is None and a.layers == 1 and a.weights == "test" and a.skew == 0.5
    f = petit_layer.parse_args(base + ["--candidates", "cta192/m32,cta56/m64w8", "--layers", "8",
                                       "--weights", "random", "--routing", "skew", "--skew", "1.0"])
    assert f.candidates == "cta192/m32,cta56/m64w8" and f.layers == 8 and f.routing == "skew"
    for bad in (["--candidates", "cta57/m32"], ["--candidates", "cta56/m48"], ["--layers", "0"],
                ["--weights", "dense"]):
        with pytest.raises(SystemExit):
            petit_layer.parse_args(base + bad)


def test_destination_controls_match_slot_loads_and_keep_six_distinct_ids():
    torch = pytest.importorskip("torch")
    profile = types.SimpleNamespace(experts=416, top_k=6)
    common = ["--ts-src", "/ts", "--out", "o", "--profile", "dsv41_flash_r32", "--capacity", "32768",
              "--tokens", "468,26934,32768", "--seed", "7", "--shared-expert", "fork", "--exact-io"]
    expected_weights = {}
    for d in (1, 4, 6):
        a = petit_layer.parse_args([*common, "--routing", f"dest{d}"])
        assert petit_layer.routing_label(vars(a)) == f"dest{d}"
        for n in (208, *a.tokens):
            loads = torch.zeros(416, dtype=torch.long)
            for rank in range(8):
                draw, _ = petit_layer.make_timed_routing(a, profile, 8, rank, "cpu")
                ids, weights = draw(n)
                assert ids.shape == (n, 6) and ids.dtype == torch.int32 and ids.is_contiguous()
                assert ids.min() >= 0 and ids.max() < 416
                assert bool((ids.sort().values.diff(dim=1) > 0).all())
                assert all(len({slot // 52 for slot in row}) == d for row in ids.tolist())
                load = torch.bincount(ids.flatten(), minlength=416)
                if n == 208:
                    assert load.tolist() == [3] * 416
                loads += load
                if rank == 0:
                    if d == 1:
                        expected_weights[n] = weights
                    assert torch.equal(weights, expected_weights[n])
            # Every rank gets the same consecutive six local slots per row, even in the tail.
            full, tail = divmod(n * 6, 52)
            assert loads.tolist() == ([full + 1] * tail + [full] * (52 - tail)) * 8
    with pytest.raises(ValueError, match="EP8"):
        petit_layer.make_timed_routing(a, profile, 4, 0, "cpu")
    for bad in (["--profile", "dsv41_flash"], ["--active-ranks", "1"], ["--counts", "f"],
                ["--placement", "p"], ["--routing", "dest2"], ["--shared-expert", "none"]):
        with pytest.raises(SystemExit):
            petit_layer.parse_args([*common, "--routing", "dest1", *bad])


def test_destination_control_accepts_campaign_counts_without_using_them(tmp_path):
    torch = pytest.importorskip("torch")
    record = tmp_path / "control.pt"
    record.write_bytes(b"provenance only")
    base = ["--ts-src", "/ts", "--tokens", "468", "--profile", "dsv41_flash_r32", "--active-ranks", "8",
            "--capacity", "32768", "--layers", "4", "--weights", "random", "--seed", "0", "--shared-expert", "fork",
            "--router-standin", "--exact-io", "--mode", "graph", "--routing", "dest4", "--stages", "--out", "o"]
    profile = types.SimpleNamespace(experts=416, top_k=6)
    direct = petit_layer.parse_args(base)
    wrapped = petit_layer.parse_args([*base, "--counts", str(record), "--count-layer", "9"])
    draw, files = petit_layer.make_timed_routing(wrapped, profile, 8, 3, "cpu")
    plain, _ = petit_layer.make_timed_routing(direct, profile, 8, 3, "cpu")
    assert str(record) in files["control_records"]
    assert all(torch.equal(a, b) for a, b in zip(draw(468), plain(468)))


def test_destination_summary_counts_remote_payloads_from_physical_ids(capsys):
    torch = pytest.importorskip("torch")
    # The first token reaches four remote GPUs from rank 7. The second stays local.
    ids = torch.tensor([[0, 1, 52, 104, 105, 208], [364, 365, 366, 367, 368, 415]])
    assert petit_layer.destination_histograms(ids, 7, 52) == [[0, 1, 0, 0, 1, 0, 0], [1, 0, 0, 0, 1, 0, 0]]
    for d in (1, 4, 6):
        assert petit_layer.main(["--route-summary", "--profile", "dsv41_flash_r32", "--tokens", "208,209",
                                 "--routing", f"dest{d}"]) == 0
        full, tail = map(json.loads, capsys.readouterr().out.splitlines())
        assert full["routes"] == 8 * 208 * 6 and full["remote_routes"] == 7 * 208 * 6
        assert full["distinct"] == 8 * 208 * d and full["distinct_remote"] == 7 * 208 * d
        assert full["distinct_per_token"] == d and full["distinct_remote_per_token"] == d * 7 / 8
        assert full["distinct_hist"][d] == 8 * 208
        assert full["distinct_remote_hist"][d - 1:d + 1] == [d * 208, (8 - d) * 208]
        assert (full["slot_min"], full["slot_max"]) == (24, 24)
        assert (tail["rotations_per_source"], tail["remainder_per_source"]) == (1, 1)
        assert (tail["slot_min"], tail["slot_max"]) == (24, 25)
        assert (tail["remote_routes"] == tail["distinct_remote"]) == (d == 6)


def test_destination_summary_uses_placed_draw_not_logical_ids(tmp_path, capsys):
    torch = pytest.importorskip("torch")
    # All logical draws select experts 0..5. The permutation puts them on six different GPUs.
    plan = torch.arange(416).reshape(52, 8).T.contiguous().flatten()
    torch.save({"physical_to_logical_map": plan[None]}, tmp_path / "plan.pt")
    counts = torch.zeros((1, 416), dtype=torch.int64)
    counts[0, :6] = 10 ** 9
    torch.save({"logical_count": counts}, tmp_path / "c.pt")
    petit_layer.main(["--route-summary", "--profile", "dsv41_flash_r32", "--tokens", "3", "--routing", "counts",
                      "--counts", str(tmp_path / "c.pt"), "--count-layer", "0", "--placement", str(tmp_path / "plan.pt")])
    summary = json.loads(capsys.readouterr().out)
    assert summary["routing"] == "counts-L0-placed"
    assert summary["distinct_hist"] == [0] * 6 + [24]
    assert summary["distinct_remote_hist"] == [0] * 5 + [18, 6]
    assert summary["remote_routes"] == summary["distinct_remote"] == 126


def test_timed_routing_keeps_test_offset_and_uniform_generator():
    torch = pytest.importorskip("torch")
    args = ["--ts-src", "/ts", "--out", "o", "--profile", "x", "--tokens", "2", "--seed", "3"]
    profile = types.SimpleNamespace(experts=8, top_k=2)
    mod = types.SimpleNamespace(_routing=lambda *x: x)
    draw, _ = petit_layer.make_timed_routing(petit_layer.parse_args(args), profile, 4, 2, "cpu", mod)
    assert draw(2) == (2, 5, profile, 4, "cpu")
    a = petit_layer.parse_args([*args, "--routing", "uniform"])
    draw, _ = petit_layer.make_timed_routing(a, profile, 4, 2, "cpu")
    ids, weights = draw(2)
    gen = torch.Generator().manual_seed(3029)
    scores = torch.rand((2, 8), generator=gen)
    assert torch.equal(ids, scores.topk(2, largest=False).indices)
    assert torch.equal(weights, torch.rand((2, 2), generator=gen).softmax(1))


def test_route_i8_reference_arguments(capsys):
    args = ["--ts-src", "/ts", "--out", "o", "--profile", "dsv41_flash_r32", "--capacity", "32768",
            "--tokens", "26934,32768"]
    assert petit_layer.parse_args(args).reference == "bf16"
    args += ["--reference", "route-i8"]
    screen = petit_layer.parse_args([*args, "--mode", "eager", "--layers", "4", "--weights", "random",
                                     "--routing", "dest6", "--shared-expert", "fork", "--exact-io"])
    assert screen.reference == "route-i8" and screen.exact_io and screen.weights == "random"
    for bad in (["--profile", "dsv41_flash_dspark"], ["--active-ranks", "7"], ["--post", "add"],
                ["--stage2-tile", "n128"], ["--candidates", "all"], ["--switch-to", "other"]):
        with pytest.raises(SystemExit):
            petit_layer.parse_args([*args, *bad])
        assert "--reference route-i8 needs" in capsys.readouterr().err


@pytest.fixture(scope="module")
def petit_cpu():
    if not (os.environ.get("TS_SRC") and os.environ.get("KFD_GUARD_LOG")
            and os.environ.get("CPU_TESTS_PLATFORM_STANDIN") == "1"):
        pytest.skip("needs TS_SRC under no-gpu-run with the CPU platform stand-in")
    mod, info = petit_layer.load_test(Path(os.environ["TS_SRC"]))
    config = mod.petit._megamoe_config(mod.petit._DSV41_FLASH_R32_PROFILE, 8, 32768)
    return mod, info["tolerance"], config


def test_route_i8_reference_dispatch(petit_cpu, monkeypatch):
    mod, _, config = petit_cpu
    launch = mod._petit_launch_module()
    monkeypatch.setattr(launch, "kPromptRouteI8Forced", None)
    combine = petit_layer.route_i8_combine(mod, config, [4096, 26934, 32768])
    assert combine is mod._route_output_module().RouteI8CombineReference
    for count in (0, 468, 4095):
        with pytest.raises(ValueError, match=f"at {count} rows"):
            petit_layer.route_i8_combine(mod, config, [26934, count])
    monkeypatch.setattr(launch, "kPromptRouteI8Forced", False)
    with pytest.raises(ValueError, match="at 26934 rows"):
        petit_layer.route_i8_combine(mod, config, [26934])
    monkeypatch.setattr(launch, "kPromptRouteI8Forced", True)
    assert config.round_capable(468)
    with pytest.raises(ValueError, match="at 468 rows"):
        petit_layer.route_i8_combine(mod, config, [468])


def test_route_i8_reference_weight_before_codec(petit_cpu, monkeypatch):
    import torch
    mod, tol, config = petit_cpu
    combine = petit_layer.route_i8_combine(mod, config, [26934])
    # Weighted BF16 maxima 36 and 20 give steps 1/2 and 1/4. In route zero
    # 0.75 rounds up to 1 and 2.25 down to 2. The second chunk has just one row.
    x = torch.zeros((257, 32), dtype=torch.bfloat16)
    routes = torch.zeros((257, 6, 32))
    routes[-1, 0, :3] = torch.tensor([120., 2.5, 7.5])
    routes[-1, 1, :3] = torch.tensor([100., -3.75, 7.5])
    weights = torch.tensor([[0.2999, 0.2, 0.1251, 0.125, 0.125, 0.125]]).expand(257, -1)
    monkeypatch.setattr(mod, "_route_reference", lambda *args: routes)
    args = (mod, x, None, weights, None, tol)
    actual = x.clone()
    actual[-1, :3] = torch.tensor([56., 0.25, 3.5])
    result = petit_layer.check_reference(actual, *args, combine)
    assert result["reference_pass"] and result["max_abs_err"] == 0
    assert not result["bf16_diagnostic"]["reference_pass"]
    assert result["bf16_diagnostic"] == petit_layer.check_reference(actual, *args)
    wrong = x.clone()
    wrong[-1, :3] = torch.tensor([56., 0., 3.75])
    bad = petit_layer.check_reference(wrong, *args, combine)
    assert bad["bf16_diagnostic"]["reference_pass"] and not bad["reference_pass"]
    assert bad["reference_error"] and bad["max_abs_err"] == 0.25
    actual[-1, 0] = 56.25  # one BF16 step, within the original relative tolerance
    assert not petit_layer.check_reference(actual, *args, combine)["reference_pass"]


def test_route_i8_reference_sparse_refresh(petit_cpu):
    import torch
    mod, tol, config = petit_cpu
    profile = mod._PROFILES["dsv41_flash_r32"]
    x = torch.empty((4, profile.hidden), dtype=torch.bfloat16)
    ids, weights = mod._routing(4, 0, profile, 8, "cpu")
    refresh, _ = mod._closures(x, ids, weights, profile, 0, 8, "cpu", 4, [4] * 8, None, None)
    refresh(0)
    codec = mod._route_output_module()
    weighted = (mod._route_reference(x, ids, profile) * weights[..., None]).bfloat16()
    values, scales = codec.RouteI8QuantizeReference(weighted)
    decoded = codec.RouteI8DequantizeReference(values, scales)
    expected = decoded.double().sum(1).bfloat16()
    result = petit_layer.check_reference(expected, mod, x, ids, weights, profile, tol,
                                         petit_layer.route_i8_combine(mod, config, [26934]))
    assert result["finite"] and result["reference_pass"]
    bf16 = mod._reference(x, ids, weights, profile)
    assert not result["bf16_diagnostic"]["reference_pass"]
    assert (float(bf16[1, 175]), float(expected[1, 175])) == (-4.21875, -4.28125)
    print("weighted", weighted[1, :, 175].tolist(), "decoded", decoded[1, :, 175].tolist())
    print("rank 0 refresh 0 [1, 175]", "BF16", float(bf16[1, 175]), "route-i8", float(expected[1, 175]))


def write_records(tmp_path, records):
    paths = []
    for record in records:
        name = record["phase"] if "phase" in record else record["args"]["out"]
        path = tmp_path / name
        path.write_text(json.dumps(record))
        paths.append(str(path))
    return paths


def test_compare_exact_checks_all_ranks_separately_from_reference(tmp_path, capsys):
    key = "TOKENSPEED_PETIT_SHARE_INPUT"
    rank = {"shared_expert_check": {"input_sha256": "x", "routed_sha256": "y", "out_sha256": "z",
                                    "finite": True, "equals_one_stream": True, "graph_equals_eager": True,
                                    "preshuffle_mode": "all"},
            "check_steps": [{"reference_pass": False, "out_sha256": "s", "finite": True,
                             "graph_equals_eager": True} for _ in range(3)], "timed_inputs_check": None}
    result = {"tokens_per_gpu": 26934, "counts": [26934] * 8, "routing": {}, "candidate": "petit", "launched": "x",
              "pass": False, "per_rank": [copy.deepcopy(rank) for _ in range(8)]}
    off = {"world_size": 8, "args": {"out": "off", "exact_io": True, "tokens": [26934]}, "profile": {},
           "petit_switches": {key: "0"}, "results": [result], "all_pass": False}
    on = copy.deepcopy(off)
    on["args"]["out"] = "on"
    on["petit_switches"][key] = "1"
    assert petit_layer.main(["--compare-exact", *write_records(tmp_path, (off, on))]) == 0
    assert "exact_io=True off_pass=False on_pass=False" in capsys.readouterr().out
    changed = copy.deepcopy(on)
    changed["args"]["reference"] = "route-i8"
    with pytest.raises(ValueError, match="different args"):
        petit_layer.compare_exact(off, changed)
    for field in ("input_sha256", "routed_sha256", "out_sha256", "finite", "graph_equals_eager", "equals_one_stream"):
        changed = copy.deepcopy(on)
        changed["results"][0]["per_rank"][7]["shared_expert_check"][field] = "changed" if "sha" in field else False
        with pytest.raises(ValueError, match="rank=7"):
            petit_layer.compare_exact(off, changed)
    with pytest.raises(ValueError, match="SHARE_INPUT"):
        petit_layer.compare_exact(off, off)
    on["results"][0]["per_rank"][1]["check_steps"][0]["out_sha256"] = "new"
    with pytest.raises(ValueError, match="different reference"):
        petit_layer.compare_exact(off, on)


def ready_args(mode, tokens, *extra):
    return petit_layer.parse_args([
        "--ts-src", "/ts", "--profile", "dsv41_flash_r32", "--active-ranks", "8", "--tokens", tokens,
        "--capacity", "32768", "--layers", "4", "--weights", "same", "--seed", "0", "--shared-expert", "fork",
        "--router-standin", "--exact-io", "--routing", "counts", "--counts", "rec", "--count-layer", "9",
        "--placement", "plan", "--mode", mode, "--reference", "route-i8" if mode == "eager" else "bf16",
        "--count-kind", "all" if mode == "eager" else "decode", *extra, "--stages", "--out", "off"])


def test_ready_check_only_skips_runner_stages_and_timing():
    for mode, tokens in (("graph", "426,468,486,510,522,558,594,636"), ("eager", "32768,26934")):
        args = ready_args(mode, tokens, "--check-only")
        assert not args.stages and petit_layer.timing_modes(args) == ()
        timed = ready_args(mode, tokens, "--unmarked-only")
        assert not timed.stages and petit_layer.timing_modes(timed) == (mode,)
        assert ready_args(mode, tokens).stages
    for bad in (["--hops"], ["--weights", "random"]):
        with pytest.raises(SystemExit):
            ready_args("graph", "468", "--check-only", *bad)
    with pytest.raises(SystemExit):
        petit_layer.parse_args(["--profile", "x", "--tokens", "1", "--ts-src", "/ts", "--out", "o", "--check-only"])


def test_ready_dispatch(petit_cpu, monkeypatch):
    mod, _, config = petit_cpu
    launch = mod._petit_launch_module()
    monkeypatch.setattr(launch, "kShareInputForced", False)
    switches = {"TOKENSPEED_PETIT_READY_TILES": "0", "TOKENSPEED_PETIT_SHARE_INPUT": "0"}
    prompt = ready_args("eager", "32768,26934")
    petit_layer.check_ready_dispatch(mod, config, prompt, switches)
    petit_layer.route_i8_combine(mod, config, prompt.tokens)
    decode = ready_args("graph", "426,468,486,510,522,558,594,636")
    petit_layer.check_ready_dispatch(mod, config, decode, switches)
    with pytest.raises(ValueError, match="fused BF16"):
        petit_layer.check_ready_dispatch(mod, config, ready_args("graph", "468,26934"), switches)
    with pytest.raises(ValueError, match="placed sparse"):
        petit_layer.check_ready_dispatch(mod, config, ready_args("eager", "26934", "--reference", "bf16"), switches)
    monkeypatch.setattr(launch, "kShareInputForced", True)
    with pytest.raises(ValueError, match="sharing active"):
        petit_layer.check_ready_dispatch(mod, config, decode, switches)


def ready_pair(mode="eager"):
    n = 32768 if mode == "eager" else 468
    args = ready_args(mode, str(n), "--check-only")
    check = {"reference_pass": True, "reference_error": None, "finite": True, "graph_equals_eager": True,
             "max_abs_err": 0.0}
    test = {"sha256": "test", "tolerance": {"atol": 2e-6, "rtol": 8e-3}}
    if mode == "eager":
        test["route_i8"] = {"sha256": "codec", "tolerance": {"atol": 0, "rtol": 0}}
        check["bf16_diagnostic"] = {"reference_pass": False}
    rank = {"check_steps": [dict(check, step=i, out_sha256=str(i)) for i in range(3)],
            "timed_inputs_check": check, "launched": [[56, True, True]],
            "shared_expert_check": {"mode": "fork", "rows": n, "layers": 4, "preshuffle_mode": "none",
                                    "input_sha256": "in", "routed_sha256": "routed", "out_sha256": "added",
                                    "finite": True, "equals_one_stream": True, "graph_equals_eager": True}}
    result = {"tokens_per_gpu": n, "counts": [n] * 8, "active_ranks": 8, "routing": {}, "candidate": "petit",
              "launched": "56/True/True", "pass": True, "graph_equals_eager": True, "timing_ms": {},
              "per_rank": [copy.deepcopy(rank) for _ in range(8)]}
    off = {"world_size": 8, "args": vars(args), "all_pass": True, "results": [result], "petit_capacity": 32768,
           "profile": {"name": args.profile, "experts": 416, "plan": {"pre": "<function f at 0x123>"}},
           "petit_switches": {"TOKENSPEED_PETIT_READY_TILES": "0", "TOKENSPEED_PETIT_SHARE_INPUT": "0"},
           "tokenspeed": {"commit": "commit", "dirty_paths": 0, "test": test}, "runtime": {"torch": "torch"},
           "tool": {"petit_layer.py": "layer", "dist_timing.py": "timing"},
           "routing_inputs": {"slots": 416, "placement": {"plan": "map"}, "counts": {"rec": "counts"}}}
    on = copy.deepcopy(off)
    on["args"]["out"] = "on"
    on["profile"]["plan"]["pre"] = "<function f at 0x456>"
    on["petit_switches"]["TOKENSPEED_PETIT_READY_TILES"] = "1"
    return off, on


@pytest.mark.parametrize("mode", ["eager", "graph"])
def test_compare_exact_ready_cli(tmp_path, capsys, mode):
    off, on = ready_pair(mode)
    for record in (off, on):
        assert not petit_layer.record_rows(record)
    pair = ["--compare-exact", *write_records(tmp_path, (off, on))]
    assert petit_layer.main([*pair, "--switch", "TOKENSPEED_PETIT_READY_TILES"]) == 0
    assert "exact_io=True off_pass=True on_pass=True" in capsys.readouterr().out
    for extra in ([], ["--switch", "OTHER"], ["--switch", "TOKENSPEED_PETIT_SHARE_INPUT"]):
        with pytest.raises(SystemExit):
            petit_layer.main([*pair, *extra])


def test_compare_exact_ready_rejects_wrong_switch_and_provenance():
    off, on = ready_pair()
    for path, key, value in [
            ((), "world_size", 4), (("args",), "seed", 1), (("args",), "exact_io", False),
            (("tokenspeed",), "commit", "other"), (("tool",), "petit_layer.py", "other"),
            (("routing_inputs", "placement"), "plan", "other"), (("profile", "plan"), "pre", "<function g at 0x1>"),
            (("runtime",), "torch", "other"), (("petit_switches",), "TOKENSPEED_PETIT_OTHER", "1"),
            (("petit_switches",), "TOKENSPEED_PETIT_READY_TILES", "0"), (("results", 0), "per_rank", []),
            (("results", 0, "per_rank", 7), "launched", []), (("results", 0), "routing", {"other": 1})]:
        changed = copy.deepcopy(on)
        parent = changed
        for part in path:
            parent = parent[part]
        parent[key] = value
        with pytest.raises(ValueError):
            petit_layer.compare_exact(off, changed, petit_layer.READY_TILES)
    for side in (off, on):
        side["petit_switches"]["TOKENSPEED_PETIT_SHARE_INPUT"] = "1"
    with pytest.raises(ValueError, match="SHARE_INPUT"):
        petit_layer.compare_exact(off, on, petit_layer.READY_TILES)
    for side in (off, on):
        del side["petit_switches"]["TOKENSPEED_PETIT_SHARE_INPUT"]
    with pytest.raises(ValueError, match="SHARE_INPUT"):
        petit_layer.compare_exact(off, on, petit_layer.READY_TILES)
    del off["petit_switches"]["TOKENSPEED_PETIT_READY_TILES"]
    with pytest.raises(ValueError, match="READY_TILES"):
        petit_layer.compare_exact(off, on, petit_layer.READY_TILES)


@pytest.mark.parametrize("mode", ["eager", "graph"])
def test_compare_exact_ready_rank_checks(mode):
    for field in ("input_sha256", "routed_sha256", "out_sha256", "graph_equals_eager", "finite", "equals_one_stream"):
        off, on = ready_pair(mode)
        on["results"][0]["per_rank"][7]["shared_expert_check"][field] = "other" if "sha" in field else False
        with pytest.raises(ValueError, match="rank=7"):
            petit_layer.compare_exact(off, on, petit_layer.READY_TILES)
    for step in (0, 1, 2, "timed"):
        for field in ("reference_pass", "graph_equals_eager", "finite"):
            off, on = ready_pair(mode)
            for record in (off, on):  # matching failures, even when aggregate flags claim success
                ranks = record["results"][0]["per_rank"]
                rank = ranks[7]
                check = rank["timed_inputs_check"] if step == "timed" else rank["check_steps"][step]
                check[field] = False
                assert not petit_layer.layer_checks(ranks)[1]
            with pytest.raises(ValueError, match="rank=7"):
                petit_layer.compare_exact(off, on, petit_layer.READY_TILES)
    off, on = ready_pair(mode)
    for record in (off, on):
        record["results"][0]["per_rank"][7]["timed_inputs_check"] = None
    with pytest.raises(ValueError, match="missing reference"):
        petit_layer.compare_exact(off, on, petit_layer.READY_TILES)


def test_compare_exact_ready_wrong_precision():
    for mode, other in (("eager", "bf16"), ("graph", "route-i8")):
        pair = ready_pair(mode)
        for record in pair:
            record["args"]["reference"] = other
        with pytest.raises(ValueError, match="reference"):
            petit_layer.compare_exact(*pair, petit_layer.READY_TILES)
    pair = ready_pair()
    for record in pair:
        record["tokenspeed"]["test"]["route_i8"]["tolerance"]["atol"] = 1
    with pytest.raises(ValueError, match="exact route-i8"):
        petit_layer.compare_exact(*pair, petit_layer.READY_TILES)


def test_compare_exact_ready_requires_all_verdicts_and_replays():
    for field in ("all_pass", "pass", "graph_equals_eager", "step", "out_sha256", "bf16_diagnostic"):
        pair = ready_pair()
        for record in pair:
            result = record["results"][0]
            if field == "all_pass":
                record[field] = False
            elif field in result:
                result[field] = False
            else:
                del result["per_rank"][7]["check_steps"][2][field]
        with pytest.raises(ValueError):
            petit_layer.compare_exact(*pair, petit_layer.READY_TILES)
    off, on = ready_pair()
    on["results"][0]["per_rank"][7]["check_steps"][2]["out_sha256"] = "changed"
    with pytest.raises(ValueError, match="different reference checks"):
        petit_layer.compare_exact(off, on, petit_layer.READY_TILES)


def test_fused_prompt_dispatch(petit_cpu, monkeypatch):
    mod, _, config = petit_cpu
    launch = mod._petit_launch_module()
    args = ready_args("eager", "32768,26934", "--unmarked-only")
    switches = {petit_layer.FUSED_PROMPT: "1", petit_layer.SHARE_INPUT: "0"}
    monkeypatch.setattr(launch, "kShareInputForced", False)
    monkeypatch.setattr(launch, "kReadyTilesForced", False)
    monkeypatch.delattr(launch, "MegaMoEFusedPrompt", raising=False)
    with pytest.raises(ValueError, match="requires MegaMoEFusedPrompt"):
        petit_layer.check_ready_dispatch(mod, config, args, switches)
    monkeypatch.setattr(launch, "MegaMoEFusedPrompt", lambda solution, n: n == 32768, raising=False)
    with pytest.raises(ValueError, match="selection at 26934"):
        petit_layer.check_ready_dispatch(mod, config, args, switches)
    for selected in (False, True):
        switches[petit_layer.FUSED_PROMPT] = str(int(selected))
        monkeypatch.setattr(launch, "MegaMoEFusedPrompt", lambda solution, n: selected)
        assert petit_layer.check_ready_dispatch(mod, config, args, switches) == {32768: selected, 26934: selected}
    monkeypatch.setattr(launch, "kReadyTilesForced", True)
    with pytest.raises(ValueError, match="selection at 32768"):
        petit_layer.check_ready_dispatch(mod, config, args, switches)
    args.weights = "random"
    with pytest.raises(ValueError, match="placed sparse"):
        petit_layer.check_ready_dispatch(mod, config, args, switches)


@pytest.mark.parametrize("selected", [False, True])
def test_fused_prompt_kernel_request(petit_cpu, monkeypatch, selected):
    from tokenspeed_kernel.thirdparty.gluon_petit import load_petit_kernel

    petit = load_petit_kernel()
    adapter = petit_cpu[0]._petit_launch_module().MegaMoESolutionAdapter
    monkeypatch.setattr(petit, "_select_mega_moe_producer_geometry", lambda *args: None)
    monkeypatch.setattr(adapter, "Kernels", lambda *args, **kwargs: kwargs)
    monkeypatch.setattr(petit_layer.Forcing, "launched", set())
    petit_layer.install_forcing(fused_prompt=selected)
    obj = types.SimpleNamespace(Config=types.SimpleNamespace(kProducerBlocks=56))
    good = {"route_i8": True}
    if selected:
        good["fused_prompt"] = True
    assert adapter.Kernels(obj, True, True, True, **good) == good
    assert petit_layer.Forcing.launched == {(56, True, True)}
    for bad in ({"fused_prompt": not selected}, {"route_i8": False}, {"ready_tiles": True}, {"share_input": True}):
        with pytest.raises(ValueError, match="kernel request"):
            adapter.Kernels(obj, True, True, True, **(good | bad))
    if selected:
        with pytest.raises(ValueError, match="kernel request"):
            adapter.Kernels(obj, True, True, True, route_i8=True)


def fused_pair(check_only=True):
    pair = ready_pair()
    for selected, record in zip((False, True), pair):
        record["experiment"] = "fused_prompt"
        switches = record["petit_switches"]
        switches[petit_layer.FUSED_PROMPT] = switches.pop(petit_layer.READY_TILES)
        record["args"]["check_only"] = check_only
        result = record["results"][0]
        result["routing"] = {"experts_hit": 384}
        for rank in result["per_rank"]:
            rank["fused_prompt"] = selected
        if not check_only:
            dt = petit_layer.dist_timing
            reps = [dt.reduce_repetition([[v]] * 8) for v in (1, 2, 3)]
            result["timing_ms"]["eager"] = dict(dt.aggregate(reps), per_repetition=reps)
    return pair


@pytest.mark.parametrize("check_only", [True, False])
def test_compare_exact_fused_prompt_cli(tmp_path, capsys, check_only):
    off, on = fused_pair(check_only)
    for record in (off, on):
        rows = petit_layer.record_rows(record)
        assert len(rows) == (0 if check_only else 3)
        assert all("experiment=fused_prompt" in row["petit_switches"] for row in rows)
    cmd = ["--compare-exact", *write_records(tmp_path, (off, on))]
    assert petit_layer.main([*cmd, "--switch", "TOKENSPEED_PETIT_FUSED_PROMPT"]) == 0
    out = capsys.readouterr().out
    assert "experiment=fused_prompt selection=off,on" in out
    assert "rows=32768 exact_io=True off_pass=True on_pass=True" in out
    for extra in ([], ["--switch", petit_layer.READY_TILES]):
        with pytest.raises(SystemExit):
            petit_layer.main([*cmd, *extra])
    for pair in ((on, off), (off, off), (off, fused_pair(not check_only)[1]), ready_pair()):
        with pytest.raises(ValueError):
            petit_layer.compare_exact(*pair, petit_layer.FUSED_PROMPT)


def test_compare_exact_fused_prompt_rejects_matching_failures():
    for field, value in (("mode", "graph"), ("reference", "bf16"), ("weights", "random"),
                         ("router_standin", False), ("stage2_tile", "n128"), ("stages", True)):
        pair = fused_pair()
        for record in pair:
            record["args"][field] = value
        with pytest.raises(ValueError, match="placed sparse"):
            petit_layer.compare_exact(*pair, petit_layer.FUSED_PROMPT)
    for key, value in ((petit_layer.READY_TILES, "0"), (petit_layer.READY_TILES, "1"),
                       (petit_layer.SHARE_INPUT, "1"), (petit_layer.SHARE_INPUT, None)):
        pair = fused_pair()
        for record in pair:
            record["petit_switches"][key] = value
        with pytest.raises(ValueError, match="SHARE_INPUT"):
            petit_layer.compare_exact(*pair, petit_layer.FUSED_PROMPT)


def test_compare_exact_fused_prompt_rejects_drift_and_fallback():
    last = ("results", 0, "per_rank", 7)
    invalid = [
        ((), "experiment", None), (last, "timed_inputs_check", None),
        ((*last, "check_steps", 2), "graph_equals_eager", False),
        ((*last, "timed_inputs_check"), "finite", False),
        ((*last, "timed_inputs_check"), "reference_pass", False),
        ((*last, "shared_expert_check"), "equals_one_stream", False),
        (("tokenspeed", "test", "route_i8", "tolerance"), "atol", 1), (("tokenspeed",), "dirty_paths", 1),
        (("results", 0), "timing_ms", {"eager": {}}), (("results", 0), "per_rank", []),
    ]
    drift = [
        (("profile", "plan"), "pre", "<function g at 0x123>"),
        (("tool",), "dist_timing.py", "other"), (("runtime",), "torch", "other"),
        (("routing_inputs", "counts"), "rec", "other"), (("routing_inputs", "placement"), "plan", "other"),
        (last, "fused_prompt", False), (last, "fused_prompt", None),
    ]
    for cases, both in ((invalid, True), (drift, False)):
        for path, key, value in cases:
            off, on = fused_pair()
            for record in (off, on) if both else (on,):
                parent = record
                for part in path:
                    parent = parent[part]
                parent[key] = value
            with pytest.raises(ValueError):
                petit_layer.compare_exact(off, on, petit_layer.FUSED_PROMPT)
    for key in ("input_sha256", "routed_sha256", "out_sha256"):
        off, on = fused_pair()
        on["results"][0]["per_rank"][7]["shared_expert_check"][key] = "changed"
        with pytest.raises(ValueError, match=f"rank=7: missing or different {key}"):
            petit_layer.compare_exact(off, on, petit_layer.FUSED_PROMPT)


def test_compare_exact_fused_prompt_rejects_bad_timing():
    off, on = fused_pair(False)
    timing = on["results"][0]["timing_ms"]
    timing["eager"]["per_repetition"].pop()
    with pytest.raises(ValueError, match="eager"):
        petit_layer.compare_exact(off, on, petit_layer.FUSED_PROMPT)
    timing.clear()
    with pytest.raises(ValueError, match="eager"):
        petit_layer.compare_exact(off, on, petit_layer.FUSED_PROMPT)


def test_counts_routing_reads_records_and_a_permutation(tmp_path) -> None:
    torch = pytest.importorskip("torch")
    base = ["--ts-src", "/ts", "--out", "o.json", "--profile", "x", "--tokens", "256"]
    for rank, hot in ((0, 2), (1, 5)):
        count = torch.ones((2, 8), dtype=torch.int64)
        count[1, hot] = 100
        torch.save({"logical_count": count, "ep_rank": rank}, tmp_path / f"r-DP{rank}.expert-load.pt")
    plan = torch.arange(8).flip(0).repeat(2, 1)
    torch.save({"physical_to_logical_map": plan}, tmp_path / "plan.pt")
    a = petit_layer.parse_args(base + ["--routing", "counts", "--counts", str(tmp_path), "--count-layer", "1",
                                       "--placement", str(tmp_path / "plan.pt")])
    assert a.routing == "counts" and a.count_layer == 1
    counts = petit_layer.load_counts(a.counts)
    assert counts[1].tolist() == [2, 2, 101, 2, 2, 101, 2, 2] and counts[0].tolist() == [2] * 8
    weight = petit_layer.count_weight(counts, 1, 8)
    assert weight.tolist() == [2.0, 2.0, 101.0, 2.0, 2.0, 101.0, 2.0, 2.0]
    # Reversed placement: expert e sits in slot 7 - e.
    assert petit_layer.placement_slots(a.placement, 1, 8).tolist() == [7, 6, 5, 4, 3, 2, 1, 0]
    torch.save({"physical_to_logical_map": torch.zeros((2, 8), dtype=torch.int64)}, tmp_path / "bad.pt")
    with pytest.raises(ValueError, match="not a permutation"):
        petit_layer.placement_slots(str(tmp_path / "bad.pt"), 0, 8)
    with pytest.raises(ValueError, match="route 8 experts, the profile 16"):
        petit_layer.count_weight(counts, 1, 16)
    with pytest.raises(ValueError, match="outside the records' 2 layers"):
        petit_layer.count_weight(counts, 2, 8)
    for bad in (["--routing", "counts"], ["--counts", str(tmp_path), "--count-layer", "0"],
                ["--placement", "plan.pt"], ["--routing", "counts", "--counts", "x"]):
        with pytest.raises(SystemExit):
            petit_layer.parse_args(base + bad)
    assert [p.name for p in petit_layer.count_files([str(tmp_path)])] == ["r-DP0.expert-load.pt", "r-DP1.expert-load.pt"]
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="holds no"):
        petit_layer.count_files([str(tmp_path / "empty")])
    # the draws: distinct experts per token, the recorded hot experts most often, then their slots
    gen = torch.Generator().manual_seed(0)
    ids = petit_layer.draw_counts(weight, None, 4096, 2, gen)
    assert ids.shape == (4096, 2) and bool((ids[:, 0] != ids[:, 1]).all())
    hits = torch.bincount(ids.flatten(), minlength=8)
    assert set(hits.topk(2).indices.tolist()) == {2, 5} and hits.sum() == 8192
    slots = petit_layer.placement_slots(a.placement, 1, 8)
    placed = petit_layer.draw_counts(weight, slots, 4096, 2, torch.Generator().manual_seed(0))
    assert torch.equal(placed, slots[ids])
    # rows of a trivial and a planned run of one recorded layer are separate keys
    assert petit_layer.routing_label(vars(a)) == "counts-L1-placed"
    assert petit_layer.routing_label({"routing": "counts", "count_layer": 1, "placement": None}) == "counts-L1"
    assert petit_layer.routing_label({"routing": "skew"}) == "skew" and petit_layer.routing_label({}) == "test"


def test_counts_routing_takes_a_replica_per_route_under_redundant_experts(tmp_path) -> None:
    """A plan with redundant experts (10 slots for 8 experts over 2 ranks): placement_row reads a layer and its
    experts; replica_router maps each drawn route to a slot holding its expert by TokenSpeed's own functions (here
    stand-ins with their contracts): hash calls dispatch_topk_ids_hashed's tensor form with the salt of
    (layer, rank) on the expert's replica table; static takes the rank's slot of the static map."""
    torch = pytest.importorskip("torch")
    # Rank 0 holds slots 0-4, rank 1 slots 5-9; expert 2 in slots 2 and 7, expert 5 in slots 4 and 5.
    row = torch.tensor([0, 1, 2, 3, 5, 5, 4, 2, 6, 7])
    torch.save({"physical_to_logical_map": torch.stack([torch.arange(10) % 8, row])}, tmp_path / "r.pt")
    got, experts = petit_layer.placement_row(str(tmp_path / "r.pt"), 1, 10)
    assert experts == 8 and torch.equal(got, row)
    with pytest.raises(ValueError, match="has no layer 2 of 10 slots"):
        petit_layer.placement_row(str(tmp_path / "r.pt"), 2, 10)
    with pytest.raises(ValueError, match="needs a --profile with its slot count"):
        petit_layer.placement_row(str(tmp_path / "r.pt"), 1, 8)
    torch.save({"physical_to_logical_map": torch.tensor([[0, 0, 1, 3]])}, tmp_path / "gap.pt")
    with pytest.raises(ValueError, match="does not place each of its 4 experts"):
        petit_layer.placement_row(str(tmp_path / "gap.pt"), 0, 4)
    calls = []

    class Dispatch:
        def __init__(self, replicas, num_replicas):
            assert replicas.dtype == num_replicas.dtype == torch.int32
            self.replicas, self.num_replicas = replicas, num_replicas

    def hashed(ids, tables, salt, *, tensor_ops):
        # a stand-in per-route choice: replica (flat index + salt) % count
        calls.append((salt, tensor_ops, ids.dtype))
        index = torch.arange(ids.numel()).view(ids.shape)
        col = (index + salt) % tables.num_replicas.long()[ids.long()]
        return tables.replicas.long()[ids.long(), col].to(ids.dtype)

    def static_map(*, logical_to_all_physical_map, num_physical_experts, ep_rank_nodes, ep_rank):
        assert num_physical_experts == 10 and ep_rank_nodes == (0, 0)
        table = logical_to_all_physical_map[0].long()
        own = [next((int(p) for p in r if p >= 0 and p // 5 == ep_rank), int(r[0])) for r in table]
        return torch.tensor([own], dtype=torch.int32)

    ops = {"ExpertDispatch": Dispatch, "dispatch_topk_ids_hashed": hashed,
           "replica_hash_salt": lambda layer, rank: 100 * layer + rank,
           "compute_logical_to_rank_dispatch_physical_map": static_map}
    ids = torch.tensor([[2, 5], [5, 2], [2, 0], [5, 1]])
    for rank in (0, 1):
        slots = petit_layer.replica_router(row, 8, "hash", 3, rank, 2, ops)(ids)
        assert calls[-1] == (300 + rank, True, torch.int32) and slots.dtype == torch.int64
        assert torch.equal(row[slots], ids)
        assert set(slots[ids == 2].tolist()) == {2, 7} and set(slots[ids == 5].tolist()) == {4, 5}
        static = petit_layer.replica_router(row, 8, "static", 3, rank, 2, ops)(ids)
        assert torch.equal(row[static], ids)
        assert static[ids == 2].unique().tolist() == [(2, 7)[rank]]
    with pytest.raises(ValueError, match="one of"):
        petit_layer.replica_router(row, 8, "random", 3, 0, 2, ops)
    base = ["--ts-src", "/ts", "--out", "o.json", "--profile", "x", "--tokens", "256"]
    a = petit_layer.parse_args(base + ["--routing", "counts", "--counts", str(tmp_path), "--count-layer", "1",
                                       "--placement", str(tmp_path / "r.pt"), "--replica-dispatch", "static"])
    assert a.replica_dispatch == "static"
    assert petit_layer.parse_args(base + ["--routing", "counts", "--counts", str(tmp_path), "--count-layer", "1",
                                          "--placement", "p.pt"]).replica_dispatch == "hash"
    for bad in (["--replica-dispatch", "static"], ["--routing", "counts", "--counts", "x", "--count-layer", "0",
                                                   "--placement", "p.pt", "--replica-dispatch", "route"]):
        with pytest.raises(SystemExit):
            petit_layer.parse_args(base + bad)


def test_replica_balance_weighs_each_choice_per_source_rank(tmp_path, monkeypatch, capsys) -> None:
    """--replica-balance: per layer, the destination ranks' expected routes under each choice from one record a
    source rank. Expert 2 sits in slots 2 (rank 0) and 7 (rank 1). hash: every source's routes of it split evenly
    over both; static: a source sends them to its own replica (the stand-in map: own rank, else the first)."""
    torch = pytest.importorskip("torch")
    row = torch.tensor([0, 1, 2, 3, 5, 5, 4, 2, 6, 7])
    torch.save({"physical_to_logical_map": torch.stack([row, row])}, tmp_path / "r.pt")
    for rank, routes_of_2 in ((0, 100), (1, 20)):
        count = torch.ones((2, 8), dtype=torch.int64)
        count[:, 2] = routes_of_2
        torch.save({"logical_count": count, "ep_rank": rank}, tmp_path / f"r-DP{rank}.expert-load.pt")

    def static_map(*, logical_to_all_physical_map, num_physical_experts, ep_rank_nodes, ep_rank):
        table = logical_to_all_physical_map[0].long()
        own = [next((int(p) for p in r if p >= 0 and p // 5 == ep_rank), int(r[0])) for r in table]
        return torch.tensor([own], dtype=torch.int32)

    ops = {"compute_logical_to_rank_dispatch_physical_map": static_map}
    sources = [torch.load(tmp_path / f"r-DP{r}.expert-load.pt")["logical_count"][1] for r in (0, 1)]
    routes, hot = petit_layer.replica_rank_loads(sources, row, 8, "hash", 1, 2, ops)
    # rank 0: experts 0, 1, 3 (2 routes each), half of expert 2's 120 and half of expert 5's 2; rank 1: the other
    # halves and experts 4, 6, 7
    assert routes == pytest.approx([6 + 60 + 1, 1 + 60 + 6]) and hot == pytest.approx([60, 60])
    routes, hot = petit_layer.replica_rank_loads(sources, row, 8, "static", 1, 2, ops)
    # each source keeps its own expert-2 and expert-5 routes
    assert routes == pytest.approx([6 + 100 + 1, 20 + 1 + 6]) and hot == pytest.approx([100, 20])
    monkeypatch.setattr(petit_layer, "ts_replica_ops", lambda: ops)
    out = tmp_path / "b.json"
    assert petit_layer.main(["--replica-balance", "--counts", str(tmp_path), "--placement", str(tmp_path / "r.pt"),
                             "--layers", "1", "--json-out", str(out)]) == 0
    got = json.loads(out.read_text())
    assert got["layers"][0]["hash"]["busiest_over_mean"] == pytest.approx(1.0)
    assert got["layers"][0]["static"]["busiest_over_mean"] == pytest.approx(107 / 67)
    assert got["layers"][0]["static"]["busiest_rank"] == 0 and got["layers"][0]["max_replicas"] == 2
    assert "static: mean busiest/mean 1.5970" in capsys.readouterr().out


def test_replica_balance_refuses_records_that_counted_no_route(tmp_path) -> None:
    """A record of 0 routes (a profile that framed nothing, r3-place's drift-o control) is refused, each such record
    named, whether every record is empty (the busiest/mean divided by a mean of 0: ZeroDivisionError before) or one of
    them is (it would have been weighed as an idle source rank)."""
    torch = pytest.importorskip("torch")
    torch.save({"physical_to_logical_map": torch.tensor([[0, 3, 1, 2]])}, tmp_path / "plan.pt")
    for name, count in (("zero0", [[0, 0, 0, 0]]), ("zero1", [[0, 0, 0, 0]]), ("load", [[40, 40, 1, 1]])):
        torch.save({"logical_count": torch.tensor(count), "ep_rank": 0}, tmp_path / f"{name}.expert-load.pt")
    for given, refused in ((("zero0", "zero1"), ("zero0", "zero1")), (("load", "zero1"), ("zero1",))):
        with pytest.raises(SystemExit) as err:
            petit_layer.main(["--replica-balance", "--counts", *(str(tmp_path / f"{g}.expert-load.pt") for g in given),
                              "--placement", str(tmp_path / "plan.pt"), "--choice", "hash"])
        message = str(err.value.code)
        assert f"{len(refused)} of 2 records counted 0 routes (--count-kind all), refused" in message
        assert all((str(tmp_path / f"{r}.expert-load.pt") in message) == (r in refused) for r in given)
    assert petit_layer.main(["--replica-balance", "--counts", str(tmp_path / "load.expert-load.pt"),
                             str(tmp_path / "load.expert-load.pt"), "--placement", str(tmp_path / "plan.pt"),
                             "--choice", "hash"]) == 0


def test_replica_balance_mix_permuted_drifts_the_load_off_the_plan(tmp_path) -> None:
    """--mix-permuted: alpha 0 leaves the counts; alpha 1 is a per-layer permutation shared by every source, so
    the summed load is permuted and its total kept; a plan that balanced the records balances the drifted load
    less well. Two ranks, four experts, one layer: the plan puts the two hot experts on different ranks."""
    torch = pytest.importorskip("torch")
    plan = torch.tensor([[0, 3, 1, 2]])  # rank 0 holds experts 0 and 3, rank 1 experts 1 and 2
    torch.save({"physical_to_logical_map": plan}, tmp_path / "plan.pt")
    for rank in (0, 1):
        torch.save({"logical_count": torch.tensor([[40, 40, 1, 1]]), "ep_rank": rank},
                   tmp_path / f"r-DP{rank}.expert-load.pt")
    sources = [petit_layer.load_counts([str(tmp_path / f"r-DP{r}.expert-load.pt")]) for r in (0, 1)]
    assert petit_layer.mix_permuted(sources, 0.0, 0) is sources
    mixed = petit_layer.mix_permuted(sources, 1.0, 3)
    assert torch.equal(mixed[0], mixed[1]) and float(mixed[0].sum()) == pytest.approx(82)
    assert sorted(mixed[0][0].tolist()) == [1, 1, 40, 40]
    half = petit_layer.mix_permuted(sources, 0.5, 3)
    assert half[0][0].tolist() == pytest.approx([(a + b) / 2 for a, b in zip([40, 40, 1, 1], mixed[0][0].tolist())])
    with pytest.raises(ValueError):
        petit_layer.mix_permuted(sources, 1.5, 0)
    outs = {}
    for alpha in (0.0, 1.0):
        out = tmp_path / f"b{alpha}.json"
        assert petit_layer.main(["--replica-balance", "--counts", str(tmp_path / "r-DP0.expert-load.pt"),
                                 str(tmp_path / "r-DP1.expert-load.pt"), "--placement", str(tmp_path / "plan.pt"),
                                 "--choice", "hash", "--mix-permuted", str(alpha), "--mix-seed", "3",
                                 "--json-out", str(out)]) == 0
        got = json.loads(out.read_text())
        assert got["mix_permuted"] == alpha and got["mix_seed"] == 3
        outs[alpha] = got["layers"][0]["hash"]["busiest_over_mean"]
    assert outs[0.0] == pytest.approx(1.0)
    # rank 0 carries experts 0 and 3: balanced when one of the permuted hot experts is there, else 80 of 82 routes
    hot = {i for i in range(4) if mixed[0][0][i] == 40}
    assert outs[1.0] == pytest.approx(1.0 if len({0, 3} & hot) == 1 else 80 / 41)


def test_counts_routing_draws_one_step_kind_of_split_records(tmp_path) -> None:
    torch = pytest.importorskip("torch")
    base = ["--ts-src", "/ts", "--out", "o.json", "--profile", "x", "--tokens", "256"]
    for rank in (0, 1):
        decode = torch.ones((2, 8), dtype=torch.int64)
        decode[1, 3] = 50  # decode steps load expert 3, prefill steps expert 6
        prefill = torch.ones((2, 8), dtype=torch.int64)
        prefill[1, 6] = 70
        torch.save({"logical_count": decode + prefill, "step_kinds": ["decode", "prefill"],
                    "logical_count_by_step_kind": torch.stack([decode, prefill]), "ep_rank": rank},
                   tmp_path / f"r-DP{rank}.expert-load.pt")
    a = petit_layer.parse_args(base + ["--routing", "counts", "--counts", str(tmp_path), "--count-layer", "1",
                                       "--count-kind", "decode"])
    assert a.count_kind == "decode"
    assert petit_layer.load_counts(a.counts, "decode")[1].tolist() == [2, 2, 2, 100, 2, 2, 2, 2]
    assert petit_layer.load_counts(a.counts, "prefill")[1].tolist() == [2, 2, 2, 2, 2, 2, 140, 2]
    assert petit_layer.load_counts(a.counts)[1].tolist() == [4, 4, 4, 102, 4, 4, 142, 4]
    assert petit_layer.parse_args(base).count_kind == "all"
    # rows of each kind, trivial and planned, are separate keys; all keeps the earlier labels
    assert petit_layer.routing_label(vars(a)) == "counts-L1-decode"
    assert petit_layer.routing_label({"routing": "counts", "count_layer": 1, "count_kind": "prefill",
                                      "placement": "plan.pt"}) == "counts-L1-prefill-placed"
    assert petit_layer.routing_label({"routing": "counts", "count_layer": 1, "count_kind": "all",
                                      "placement": None}) == "counts-L1"
    torch.save({"logical_count": torch.ones((2, 8), dtype=torch.int64)}, tmp_path / "total.pt")
    with pytest.raises(ValueError, match="not split by step kind"):
        petit_layer.load_counts([str(tmp_path / "total.pt")], "decode")
    for bad in (["--count-kind", "decode"], ["--routing", "uniform", "--count-kind", "prefill"],
                ["--routing", "counts", "--counts", "x", "--count-layer", "0", "--count-kind", "mixed"]):
        with pytest.raises(SystemExit):
            petit_layer.parse_args(base + bad)


def test_candidate_names_and_expected_launch() -> None:
    assert petit_layer.candidate_names(None, 384) is None
    flash = petit_layer.candidate_names("all", 384)
    assert len(flash) == 12 and flash[0] == "cta56/m32" and "cta192/m64w8" in flash
    # with 128 experts cta192 is cta128 (kProducerBlocks = min(blocks, experts)), so 'all' drops it
    dspark = petit_layer.candidate_names("all", 128)
    assert len(dspark) == 9 and not any(n.startswith("cta192") for n in dspark)
    with pytest.raises(ValueError, match="unknown candidates"):
        petit_layer.candidate_names("cta192/m32", 128)
    assert petit_layer.expected_launch("cta192/m64w4", 384) == (192, True, False)
    assert petit_layer.expected_launch("cta192/m32", 128) == (128, False, False)


def test_fit_line_and_split_chunk(tmp_path) -> None:
    rows = tmp_path / "rows.csv"
    fields = ["profile", "routing", "mode", "active_ranks", "candidate", "tokens_per_gpu", "repetition",
              "max_over_ranks_median_ms"]
    with rows.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for n in (128, 256, 512, 1024):
            for k, d in enumerate((-0.01, 0.0, 0.01)):  # t = 0.3 + 0.0004 n, median exact
                w.writerow({"profile": "dsv41_flash", "routing": "test", "mode": "eager", "active_ranks": 1,
                            "candidate": "petit", "tokens_per_gpu": n, "repetition": k,
                            "max_over_ranks_median_ms": 0.3 + 0.0004 * n + d})
    text = petit_layer.fit_table(list(csv.DictReader(rows.open())), layers=40, chunks=(4096, 8192, 1536))
    assert "fit t = 0.3000 ms + 0.4000 us x rows" in text
    assert "| 1024 | 0.7096 [0.6996, 0.7196] | 3 | 0.7096 | +0.0000 | 42% | 28.38 |" in text
    assert "| 8192 | 8 | 227.07 | 8.00x | 27.72 |" in text  # 40 x 8 x 0.7096
    assert "| 1536 | 2 | 48.58 | 1.71x |" in text  # 40 x (0.7096 + 0.3 + 0.0004 x 512)
    assert petit_layer.main(["--fit", str(rows), "--fit-layers", "40", "--fit-chunks", "4096",
                             "--where", "routing=test"]) == 0
    with pytest.raises(SystemExit):  # the model's layer count is not assumed
        petit_layer.main(["--fit", str(rows)])


# --- --stages, --tokens 0, distinct_local_experts ---

def test_parse_stages_zero_tokens_and_marker_cost() -> None:
    base = ["--ts-src", "/ts", "--out", "o.json", "--profile", "x"]
    a = petit_layer.parse_args(base + ["--tokens", "0,1,2,6"])
    assert a.tokens == [0, 1, 2, 6] and a.stages is False and a.marker_us is None
    b = petit_layer.parse_args(base + ["--tokens", "0", "--stages", "--marker-us", "5.011"])
    assert b.stages and b.marker_us == 5.011
    with pytest.raises(SystemExit):
        petit_layer.parse_args(base + ["--tokens", "1", "--stages", "--marker-us", "-1"])
    assert petit_layer.check_tokens([0, 1024]) == [0, 1024]


def test_distinct_local_experts() -> None:
    load = [0] * 16
    for e in (0, 0, 3, 5, 12, 15, 15):
        load[e] += 1
    assert petit_layer.distinct_local_experts(load, 4) == [2, 1, 0, 2]
    assert petit_layer.distinct_local_experts([0] * 384, 4) == [0, 0, 0, 0]


def _points(layer, t0, d=(0.010, 0.050, 0.020, 0.016, 0.005)):
    t = [t0]
    for v in d:
        t.append(t[-1] + v)
    return [f"{layer}:{m}" for m in petit_layer.STAGE_MARKS], t


def test_stage_split_per_layer_and_mean() -> None:
    n0, t0 = _points(0, 1.0)
    n1, t1 = _points(1, 2.0, (0.012, 0.054, 0.024, 0.018, 0.007))
    per = petit_layer.stage_split(n0 + n1, t0 + t1, 2)
    assert per[0] == pytest.approx({"prep": 0.010, "s1": 0.050, "s2": 0.020, "comb": 0.016, "post": 0.005})
    mean = petit_layer.mean_stages(per)
    assert mean == pytest.approx({"prep": 0.011, "s1": 0.052, "s2": 0.022, "comb": 0.017, "post": 0.006})
    with pytest.raises(ValueError, match="not recorded"):
        petit_layer.stage_split(n0[:-1], t0[:-1], 1)
    with pytest.raises(ValueError, match="twice"):
        petit_layer.stage_split(n0 + n0, t0 + t0, 1)
    # names without a layer prefix (layer 0)
    bare = [m for m in petit_layer.STAGE_MARKS]
    assert petit_layer.stage_split(bare, t0, 1) == per[:1]


def test_stage_closure_arithmetic() -> None:
    raw = {"prep": 0.016, "s1": 0.056, "s2": 0.026, "comb": 0.022, "post": 0.006}
    # 6 timing points: marked 0.140 vs unmarked 0.104 -> 6 us each from this run
    c = petit_layer.stage_closure(raw, 0.104, 0.140)
    assert c["marker_cost_run_ms"] == pytest.approx(0.006) and c["marker_cost_ms"] == pytest.approx(0.006)
    assert c["marker_cost_source"] == "run"
    assert c["stage_net_ms"] == pytest.approx({"prep": 0.010, "s1": 0.050, "s2": 0.020, "comb": 0.016, "post": 0.0})
    assert c["stage_sum_raw_ms"] == pytest.approx(0.126) and c["stage_sum_net_ms"] == pytest.approx(0.096)
    assert c["closure_gap_ms"] == pytest.approx(0.008) and c["closure_ratio"] == pytest.approx(0.096 / 0.104)
    g = petit_layer.stage_closure(raw, 0.104, 0.140, marker_ms=0.005011)
    assert g["marker_cost_source"] == "--marker-us" and g["stage_net_ms"]["s1"] == pytest.approx(0.050989)


def _rep(values):
    return {"per_rank_median_ms": list(values), "max_over_ranks_median_ms": max(values),
            "max_over_ranks_min_ms": max(values), "max_over_ranks_max_ms": max(values)}


def test_stage_rows(tmp_path) -> None:
    def result(tokens, active, s1, s2, comb, prep, experts):
        raw = {"prep": prep + 0.006, "s1": s1 + 0.006, "s2": s2 + 0.006, "comb": comb + 0.006, "post": 0.006}
        stages = {s: _rep([v, v - 0.001, v, v]) for s, v in raw.items()}
        unmarked, marked = _rep([0.1] * 4), _rep([0.136] * 4)
        clos = [petit_layer.repetition_closure(stages, unmarked, marked, None)] * 3
        timing = {"max_over_ranks_ms": {}, "per_rank_ms": [], "per_repetition": [unmarked] * 3}
        return {"tokens_per_gpu": tokens, "active_ranks": active, "pass": True,
                "routing": {"distinct_local_experts": experts},
                "timing_ms": {"graph": timing},
                "stages_ms": {"graph": {"closure_per_repetition": clos}}}
    record = {"args": {"routing": "test", "seed": 0, "iters": 50, "layers": 40}, "world_size": 4,
              "profile": {"name": "dsv41_flash"},
              "tokenspeed": {"commit": "e" * 40, "test": {"sha256": "a" * 64}},
              "results": [result(0, 4, 0.040, 0.004, 0.017, 0.0, [0, 0, 0, 0]),
                          result(6, 1, 0.058, 0.018, 0.017, 0.011, [9, 8, 10, 9])]}
    src = tmp_path / "petit.json"
    src.write_text(json.dumps(record))
    out = tmp_path / "rows.csv"
    assert petit_layer.main(["--rows", str(out), str(src)]) == 0
    rows = list(csv.DictReader(out.open()))
    assert len(rows) == 6
    b1 = [r for r in rows if r["tokens_per_gpu"] == "6"][0]
    assert b1["distinct_local_experts"] == "9 8 10 9" and b1["distinct_local_experts_max"] == "10"
    assert float(b1["marker_cost_ms"]) == pytest.approx(0.006)
    assert float(b1["s1_net_ms"]) == pytest.approx(0.058) and float(b1["post_net_ms"]) == pytest.approx(0.0)
    assert float(b1["stage_sum_net_ms"]) == pytest.approx(0.104)
    # a record without --stages or distinct_local_experts leaves the new columns empty
    old = tmp_path / "old.json"
    old.write_text(json.dumps(_record()))
    assert petit_layer.main(["--rows", str(tmp_path / "old.csv"), str(old)]) == 0
    r0 = next(csv.DictReader((tmp_path / "old.csv").open()))
    assert r0["s1_ms"] == "" and r0["distinct_local_experts"] == ""


def test_marked_launch_records_around_the_launch_and_passes_warmup() -> None:
    calls = []

    class Kernel:
        warmup = "warmup-fn"

        def __getitem__(self, grid):
            return lambda *a, **k: calls.append(("launch", grid, a))
    w = petit_layer._MarkedLaunch(Kernel(), "petit.comb", "petit.comb_end")
    assert w.warmup == "warmup-fn"
    w[(128,)](1, 2)   # hook off: launch only
    petit_layer.Stages.mark = lambda name: calls.append(("mark", name))
    try:
        w[(128,)](3)
    finally:
        petit_layer.Stages.mark = None
    assert calls == [("launch", (128,), (1, 2)), ("mark", "petit.comb"), ("launch", (128,), (3,)),
                     ("mark", "petit.comb_end")]


def test_step_timing_source_from_the_owner_diff() -> None:
    src = petit_layer.step_timing_source(petit_layer.STEP_TIMING_DIFF.read_text())
    assert src.startswith('"""TEST-ONLY decode-step component timing')
    for fn in ("def mark(", "def capture_begin(", "def capture_end(", "def before_replay(", "def after_replay(",
               "def _harvest(", "external=True"):
        assert fn in src
    compile(src, "step_timing.py", "exec")
    with pytest.raises(RuntimeError):
        petit_layer.step_timing_source("diff --git a/x b/x\n+x\n")


def test_load_step_timing_keeps_records_in_memory(tmp_path) -> None:
    pytest.importorskip("torch")
    before = os.environ.get("TS_STEP_TIMING")
    st = petit_layer.load_step_timing(str(tmp_path / "st"))
    assert st.ENABLED and st._EVERY == 1 and os.environ.get("TS_STEP_TIMING") == before
    st._write({"type": "seq", "names": []})
    assert st.RECORDS == [{"type": "seq", "names": []}] and not (tmp_path / "st").exists()
    assert len(st.SOURCE_SHA256) == 64



class _FakeClock:
    """A device timeline for the step-timing writer's events: record() stamps the current time, and a replay of a
    marked graph re-records the graph's marker events (as a captured graph's event nodes are) 101 and 102 after
    its start, then ends 3 later."""

    def __init__(self):
        self.now = 0
        clock = self

        class Event:
            def __init__(self, enable_timing=False, external=False):
                self.t = None

            def record(self, stream=None):
                self.t = clock.now

            def query(self):
                return self.t is not None

            def synchronize(self):
                pass

            def elapsed_time(self, other):
                return other.t - self.t
        self.cuda = type("cuda", (), {"Event": Event})


class _FakeMarkedGraph:
    def __init__(self, clock, pool):
        self.clock, self.pool, self.replays = clock, pool, 0

    def replay(self):
        self.replays += 1
        self.clock.now += 100
        for i, ev in enumerate(self.pool):
            ev.t = self.clock.now + 1 + i
        self.clock.now += 3


def _marked_writer(tmp_path):
    st = petit_layer.load_step_timing(str(tmp_path / "st"))
    clock = _FakeClock()
    st.torch = clock  # the writer's events (torch.cuda.Event) on the fake timeline
    pool = [clock.cuda.Event() for _ in range(2)]
    graph = _FakeMarkedGraph(clock, pool)
    seq = st._Seq(0, pool, None)
    seq.names = ["0:petit.s1", "0:petit.s2"]
    st._S.seqs[id(graph)] = seq
    return st, graph


def test_stages_graph_harvests_every_sample_with_its_own_timing_points(tmp_path) -> None:
    pytest.importorskip("torch")
    st, graph = _marked_writer(tmp_path)
    steps = petit_layer.sample_marked_replays(st, graph, 20)
    # every sampled replay is written (r15: "--stages graph: 19 of 20 calls harvested" at TokenSpeed 579ca8fb),
    # each with its own replay's points (101, 102 after its begin), read before the next replay re-records them
    assert len(steps) == 20 and graph.replays == 40
    assert [r["t"] for r in steps] == [[101, 102]] * 20
    assert st.RECORDS == [] and st._S.pending == []
    # a second block starts clean: nothing of the first is left to be counted in it
    assert len(petit_layer.sample_marked_replays(st, graph, 3)) == 3


def test_step_timing_harvest_alone_keeps_the_last_sample(tmp_path) -> None:
    # why sample_marked_replays does not call the writer's _harvest(): it keeps the open (last) sampled step
    pytest.importorskip("torch")
    st, graph = _marked_writer(tmp_path)
    for _ in range(3):
        st._harvest()
        graph.replay()
        token = st.before_replay(graph)
        graph.replay()
        st.after_replay(token)
    st._harvest()
    steps = [r for r in st.RECORDS if r.get("type") == "step"]
    assert len(steps) == 2 and len(st._S.pending) == 1
    assert [r["t"] for r in steps] == [[204, 205]] * 2  # the next, unsampled replay's points

def test_stage_table_per_rank_and_max() -> None:
    def cell(scale):
        net = {n: scale * (i + 1) * 1e-3 for i, n in enumerate(petit_layer.STAGES)}
        return {"stage_net_ms": net, "stage_sum_net_ms": sum(net.values()), "unmarked_call_ms": 0.016,
                "closure_ratio": sum(net.values()) / 0.016}
    reps = [{"per_rank": [cell(1.0), cell(2.0)], "max_over_ranks": cell(2.0)},
            {"per_rank": [cell(1.0), cell(2.0)], "max_over_ranks": cell(2.0)}]
    record = {"results": [{"tokens_per_gpu": 6, "active_ranks": 1, "candidate": "petit",
                           "routing": {"distinct_local_experts": [9, 10]},
                           "stages_ms": {"graph": {"closure_per_repetition": reps}}}]}
    lines = petit_layer.stage_table(record).splitlines()
    assert len(lines) == 2 + 3  # header, rule, ranks 0 and 1, max
    assert lines[2].startswith("| graph | 6 | 1 | petit | 9 10 | 0 | 1.0 [1.0, 1.0] | 2.0 [2.0, 2.0] |")
    assert "| max | 2.0 [2.0, 2.0] | 4.0 [4.0, 4.0] |" in lines[4]
    assert lines[4].endswith("| 30.0 [30.0, 30.0] | 16.0 [16.0, 16.0] | 1.875 |")
    assert petit_layer.stage_table({"results": [{"tokens_per_gpu": 1, "stages_ms": {}}]}).count("\n") == 1


def test_stage_split_routed_path_tail_and_the_marks_cost(tmp_path) -> None:
    # Raw stages (marker cost included) split into the routed path (prep..comb) and the tail (post), per rank and
    # as each repetition's max over ranks; marked and unmarked calls and their gap (unmarked - marked).
    def cell(prep, s1, s2, comb, post, marked, unmarked):
        raw = dict(zip(petit_layer.STAGES, (prep, s1, s2, comb, post)))
        raw = {k: v * 1e-3 for k, v in raw.items()}
        return {"stage_raw_ms": raw, "stage_net_ms": raw, "marked_call_ms": marked * 1e-3,
                "unmarked_call_ms": unmarked * 1e-3, "marker_cost_ms": (marked - unmarked) / 6 * 1e-3}

    def record(cells_by_rep, routes):
        reps = [{"per_rank": cells, "max_over_ranks": cells[0]} for cells in cells_by_rep]
        return {"results": [{"tokens_per_gpu": 466, "routing": {"routes_by_source_rank_to_destination_rank":
                                                                  [[r // 2 for r in routes]] * 2},
                             "stages_ms": {"graph": {"closure_per_repetition": reps}}}]}

    base = record([[cell(60, 300, 4, 50, 14, 450, 435), cell(60, 330, 4, 20, 14, 450, 435)]] * 3, [100, 200])
    cand = record([[cell(60, 350, 5, 5, 20, 445, 463), cell(60, 352, 5, 5, 18, 445, 463)]] * 3, [100, 200])
    rows = petit_layer.stage_split_rows(base, cand)
    assert [r["rank"] for r in rows] == [0, 1, "max"]
    r0, r1, top = rows
    assert r0["routes"] == 100 and r1["routes"] == 200 and top["routes"] == 200
    assert round(r0["base"]["routed"], 6) == 414 and round(r0["cand"]["routed"], 6) == 420
    assert round(r1["d_routed"], 6) == 422 - 414 and round(r1["d_tail"], 6) == 4
    # the max row takes the max over ranks of each per-rank sum, not of the stages one by one
    assert round(top["base"]["routed"], 6) == 414 and round(top["cand"]["routed"], 6) == 422
    assert round(top["base"]["gap"], 6) == -15 and round(top["cand"]["gap"], 6) == 18 and round(top["d_gap"], 6) == 33
    assert round(top["d_marked"], 6) == -5 and round(top["d_unmarked"], 6) == 28
    lines = petit_layer.stage_split_markdown(rows).splitlines()
    assert len(lines) == 2 + 3 and lines[-1].startswith("| graph | 466 | max | 200 | 414.0 | 422.0 | +8.0 |")
    # a token count only one record has is left out
    other = record([[cell(1, 1, 1, 1, 1, 9, 5)] * 2] * 3, [1, 1])
    other["results"][0]["tokens_per_gpu"] = 64
    assert petit_layer.stage_split_rows(base, other) == []
    assert petit_layer.stage_split_unmatched(base, other) == ([(466, "graph")], [(64, "graph")])
    assert petit_layer.stage_split_unmatched(base, cand) == ([], [])
    # a pair that shares nothing, or whose shared rows differ in rank count, is refused, not printed empty
    with pytest.raises(ValueError, match="rank count"):
        petit_layer.stage_split_rows(base, record([[cell(60, 300, 4, 50, 14, 450, 435)]] * 3, [100]))
    with pytest.raises(SystemExit, match="usage"):
        petit_layer.main(["--stage-split", "only-one.json"])
    profile = {"profile": {"name": "p"}}
    (tmp_path / "base.json").write_text(json.dumps(dict(base, **profile)))
    (tmp_path / "other.json").write_text(json.dumps(dict(other, **profile)))
    with pytest.raises(SystemExit, match="share no"):
        petit_layer.main(["--stage-split", str(tmp_path / "base.json"), str(tmp_path / "other.json")])


def test_petit_switches_recorded_and_labelled():
    env = {"TOKENSPEED_PETIT_FUSE_PREP": "1", "TOKENSPEED_PETIT_STAGE1_N128": "0", "HIP_VISIBLE_DEVICES": "0"}
    switches = petit_layer.petit_switches(env)
    assert switches == {"TOKENSPEED_PETIT_FUSE_PREP": "1", "TOKENSPEED_PETIT_STAGE1_N128": "0"}
    assert petit_layer.switches_label(switches) == "FUSE_PREP=1;STAGE1_N128=0"
    assert petit_layer.switches_label({}) == "off"
    assert "petit_switches" in petit_layer.ROW_FIELDS


STEP = dict(baseline="off", target_profile="dsv41_flash", target_layers=40, draft_profile="dsv41_flash_dspark",
            draft_layers=3, draft_active_ranks="4", draft_tokens="6")


def test_project_step_against_switch_off():
    def row(profile, act, tok, sw, ms):
        return {"profile": profile, "mode": "graph", "active_ranks": act, "tokens_per_gpu": tok,
                "candidate": "petit", "petit_switches": sw, "max_over_ranks_median_ms": ms}
    rows = [row("dsv41_flash", "1", "6", "off", 0.0912), row("dsv41_flash", "1", "6", "off", 0.0914),
            row("dsv41_flash", "1", "6", "off", 0.0910), row("dsv41_flash", "1", "6", "FUSE_PREP=1", 0.0862),
            row("dsv41_flash_dspark", "4", "6", "off", 0.1123), row("dsv41_flash_dspark", "4", "6", "FUSE_PREP=1", 0.1083)]
    res = petit_layer.project_step(rows, **STEP)
    flash = [r for r in res if r["profile"] == "dsv41_flash"][0]
    assert flash["delta_us"] == -5.0 and flash["draft_delta_us"] == -4.0
    assert flash["step_delta_ms"] == round((40 * -5.0 + 3 * -4.0) / 1000, 3)
    assert [r for r in res if r["profile"] == "dsv41_flash_dspark"][0]["delta_us"] == -4.0
    no_draft = petit_layer.project_step(rows, baseline="off", target_profile="dsv41_flash", target_layers=40)
    assert [r for r in no_draft if r["profile"] == "dsv41_flash"][0]["step_delta_ms"] == round(40 * -5.0 / 1000, 3)
    with pytest.raises(ValueError, match="draft_profile"):
        petit_layer.project_step(rows, baseline="off", target_profile="dsv41_flash", target_layers=40, draft_layers=3)


def test_project_cli_needs_the_model_counts(tmp_path, capsys):
    path = tmp_path / "rows.csv"
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["profile", "mode", "active_ranks", "tokens_per_gpu", "candidate",
                                           "post", "petit_switches", "max_over_ranks_median_ms"])
        w.writeheader()
        for sw, ms in (("off", 0.0910), ("FUSE_PREP=1", 0.0860)):
            w.writerow({"profile": "m", "mode": "graph", "active_ranks": 1, "tokens_per_gpu": 6, "candidate": "petit",
                        "post": "none", "petit_switches": sw, "max_over_ranks_median_ms": ms})
    with pytest.raises(SystemExit):
        petit_layer.main(["--project", str(path), "--target-profile", "m", "--target-layers", "61"])
    with pytest.raises(SystemExit):  # a draft term needs its profile, ranks and tokens
        petit_layer.main(["--project", str(path), "--target-profile", "m", "--target-layers", "61",
                          "--draft-layers", "3"])
    assert petit_layer.main(["--project", str(path), "--target-profile", "m", "--target-layers", "61",
                             "--draft-layers", "0"]) == 0
    assert "| m | 1 | 6 | none | FUSE_PREP=1 | 91.0 | 86.0 | -5.0 |  | -0.305 |" in capsys.readouterr().out


def test_post_mode_geometry_and_ops():
    assert petit_layer.parse_args(["--ts-src", "/ts", "--out", "o.json", "--profile", "x", "--tokens", "1"]).post == "none"
    assert petit_layer.parse_args(["--ts-src", "/ts", "--out", "o.json", "--profile", "x", "--tokens", "1",
                                   "--post", "copy-add"]).post == "copy-add"
    with pytest.raises(SystemExit):
        petit_layer.parse_args(["--ts-src", "/ts", "--out", "o.json", "--profile", "x", "--tokens", "1", "--post", "x"])
    assert petit_layer.post_geometry("add", [6, 0, 0, 0], 0) == (6, 0)
    assert petit_layer.post_geometry("add", [6, 0, 0, 0], 2) == (0, 0)
    assert petit_layer.post_geometry("copy-add", [2, 2, 2, 0], 2) == (6, 4)
    assert petit_layer.post_geometry("copy-add", [2, 2, 2, 0], 3) == (6, 6)  # 0-row rank keeps its shared rows
    with pytest.raises(ValueError):
        petit_layer.post_geometry("none", [1], 0)
    assert "post" in petit_layer.ROW_FIELDS
    torch = pytest.importorskip("torch")
    routed = torch.randn(2, 8).to(torch.bfloat16)
    fn = lambda: routed  # noqa: E731
    assert petit_layer.with_post(fn, "none", None, None, 0, 2) is fn
    shared, out = torch.randn(2, 8).to(torch.bfloat16), torch.empty(2, 8, dtype=torch.bfloat16)
    assert torch.equal(petit_layer.with_post(fn, "add", shared, out, 0, 2)(), routed + shared)
    shared6, out6 = torch.randn(6, 8).to(torch.bfloat16), torch.empty(6, 8, dtype=torch.bfloat16)
    got = petit_layer.with_post(fn, "copy-add", shared6, out6, 4, 2)()
    assert torch.equal(got, shared6[4:6] + routed) and torch.equal(out6[:4], shared6[:4])
    zeros = torch.zeros(6, 8, dtype=torch.bfloat16)  # what the GPU path passes: post is exact
    assert torch.equal(petit_layer.with_post(fn, "copy-add", zeros, out6, 2, 2)(), routed)
    empty = lambda: routed[:0]  # noqa: E731
    assert petit_layer.with_post(empty, "copy-add", shared6, out6, 6, 0)().shape == (0, 8)
    assert torch.equal(out6, shared6)


def test_rows_carry_post_mode():
    record = {"args": {"post": "add"}, "profile": {"name": "p"}, "world_size": 4, "tokenspeed": {"test": {"sha256": "s"}},
              "results": [{"tokens_per_gpu": 1, "pass": True, "timing_ms": {"graph": {"per_repetition": [
                  {"max_over_ranks_median_ms": 1.0, "max_over_ranks_min_ms": 1.0, "max_over_ranks_max_ms": 1.0,
                   "per_rank_median_ms": [1.0]}]}}}]}
    rows = petit_layer.record_rows(record, "x.json")
    assert rows[0]["post"] == "add"
    record["args"] = {}
    assert petit_layer.record_rows(record, "x.json")[0]["post"] == "none"


def test_project_step_keeps_post_modes_apart():
    def row(post, sw, ms):
        return {"profile": "dsv41_flash", "mode": "graph", "active_ranks": "1", "tokens_per_gpu": "6",
                "candidate": "petit", "petit_switches": sw, "post": post, "max_over_ranks_median_ms": ms}
    rows = [row("none", "off", 0.090), row("none", "FUSE_POST=1", 0.088), row("add", "off", 0.095),
            row("add", "FUSE_POST=1", 0.089)]
    res = {r["post"]: r for r in petit_layer.project_step(rows, **STEP)}
    assert res["none"]["delta_us"] == -2.0 and res["add"]["delta_us"] == -6.0
    assert res["add"]["baseline_us"] == 95.0


def test_stage2_tile_forcing_and_label():
    a = petit_layer.parse_args(["--ts-src", "/ts", "--profile", "dsv41_flash", "--tokens", "6", "--out", "x.json"])
    assert a.stage2_tile == "petit"
    a = petit_layer.parse_args(["--ts-src", "/ts", "--profile", "dsv41_flash", "--tokens", "6", "--out", "x.json",
                                "--stage2-tile", "n128"])
    assert a.stage2_tile == "n128"
    with pytest.raises(SystemExit):
        petit_layer.parse_args(["--ts-src", "/ts", "--profile", "dsv41_flash", "--tokens", "6", "--out", "x.json",
                                "--stage2-tile", "n64"])
    kw = {"reduce_routes": True}
    assert petit_layer.stage2_kwargs(kw, None, False) == kw  # Petit's own choice passes through
    assert petit_layer.stage2_kwargs({"stage2_n128": True}, None, True) == {"stage2_n128": True}
    assert petit_layer.stage2_kwargs({"stage2_n128": True, "n128": True}, "n256", True) == {"n128": True}
    assert petit_layer.stage2_kwargs(kw, "n128", True) == {"reduce_routes": True, "stage2_n128": True}
    assert kw == {"reduce_routes": True}  # not mutated
    with pytest.raises(RuntimeError, match="stage2_n128"):
        petit_layer.stage2_kwargs(kw, "n128", False)  # a TokenSpeed without stage2_n128
    assert petit_layer.expected_launch("cta56/m32", 384) == (56, False, False)
    assert petit_layer.expected_launch("cta56/m32", 384, "n256") == (56, False, False)
    assert petit_layer.expected_launch("cta56/m32", 384, "n128") == (56, False, False, "s2n128")
    assert petit_layer.run_label({}) == "off"
    assert petit_layer.run_label({}, "n128") == "stage2_tile=n128"
    sel = {"TOKENSPEED_PETIT_FUSE_PREP": "1"}
    assert petit_layer.run_label(sel, "petit") == "FUSE_PREP=1"
    assert petit_layer.run_label(sel, "n256") == "FUSE_PREP=1;stage2_tile=n256"
    assert "stage2_tile" in petit_layer.ROW_FIELDS


def test_rows_and_project_keep_forced_stage2_apart():
    def record(tile, ms):
        return {"profile": {"name": "dsv41_flash"}, "world_size": 4, "petit_switches": {},
                "tokenspeed": {"commit": "c", "test": {"sha256": "t"}},
                "args": {"routing": "test", "seed": 0, "layers": 40, "iters": 50, "stage2_tile": tile},
                "results": [{"tokens_per_gpu": 6, "active_ranks": 1, "candidate": "petit", "pass": True,
                             "timing_ms": {"graph": {"per_repetition": [
                                 {"max_over_ranks_median_ms": ms, "max_over_ranks_min_ms": ms,
                                  "max_over_ranks_max_ms": ms, "per_rank_median_ms": [ms]}] * 3}}}]}
    rows = petit_layer.record_rows(record("petit", 0.0900)) + petit_layer.record_rows(record("n128", 0.0880))
    assert {r["petit_switches"] for r in rows} == {"off", "stage2_tile=n128"}
    assert {r["stage2_tile"] for r in rows} == {"petit", "n128"}
    res = [r for r in petit_layer.project_step(rows, **STEP) if r["profile"] == "dsv41_flash"]
    assert len(res) == 1 and res[0]["delta_us"] == -2.0


def test_fused_post_modes_and_label():
    import contextlib
    assert petit_layer.post_geometry("fused-add", [6, 0, 0, 0], 0) == (6, 0)
    assert petit_layer.post_geometry("fused-copy-add", [2, 2, 2, 0], 2) == (6, 4)
    assert petit_layer.run_label({}, "petit", "fused-add") == "post=fused"
    assert petit_layer.run_label({}, "petit", "add") == "off"
    assert petit_layer.run_label({"TOKENSPEED_PETIT_FUSE_PREP": "1"}, "n128", "fused-copy-add") == \
        "FUSE_PREP=1;stage2_tile=n128;post=fused"
    torch = pytest.importorskip("torch")
    routed = torch.randn(2, 8).to(torch.bfloat16)
    scopes = []

    @contextlib.contextmanager
    def combine_post(residual, out=None, ready=None):  # what Petit's combine does with the scope
        scopes.append((residual, out))
        yield
        out.copy_((residual.float() + routed.float()).to(torch.bfloat16))

    with pytest.raises(RuntimeError, match="petit_combine_post"):
        petit_layer.with_post(lambda: routed, "fused-add", None, None, 0, 2)
    shared, out = torch.randn(2, 8).to(torch.bfloat16), torch.empty(2, 8, dtype=torch.bfloat16)
    got = petit_layer.with_post(lambda: routed, "fused-add", shared, out, 0, 2, combine_post)()
    assert got is out and scopes[-1][0] is shared and scopes[-1][1] is out
    assert torch.equal(got, (shared.float() + routed.float()).to(torch.bfloat16))
    shared6, out6 = torch.randn(6, 8).to(torch.bfloat16), torch.empty(6, 8, dtype=torch.bfloat16)
    got = petit_layer.with_post(lambda: routed, "fused-copy-add", shared6, out6, 4, 2, combine_post)()
    assert got.data_ptr() == out6[4:6].data_ptr() and torch.equal(out6[:4], shared6[:4])
    assert scopes[-1][0].data_ptr() == scopes[-1][1].data_ptr()  # residual aliases out (in place)


def test_rows_label_fused_post_against_the_separate_post():
    def record(profile, active, post, ms):
        return {"profile": {"name": profile}, "world_size": 4, "petit_switches": {},
                "tokenspeed": {"commit": "c", "test": {"sha256": "t"}},
                "args": {"routing": "test", "seed": 0, "layers": 40, "iters": 50, "post": post},
                "results": [{"tokens_per_gpu": 6, "active_ranks": active, "candidate": "petit", "pass": True,
                             "timing_ms": {"graph": {"per_repetition": [
                                 {"max_over_ranks_median_ms": ms, "max_over_ranks_min_ms": ms,
                                  "max_over_ranks_max_ms": ms, "per_rank_median_ms": [ms]}] * 3}}}]}
    rows = petit_layer.record_rows(record("dsv41_flash", 1, "add", 0.0954)) + \
        petit_layer.record_rows(record("dsv41_flash", 1, "fused-add", 0.0940))
    assert {r["post"] for r in rows} == {"add"}
    assert {r["petit_switches"] for r in rows} == {"off", "post=fused"}
    # the draft MoE run the same way: its fused-post change enters the step at the draft's post op
    rows += petit_layer.record_rows(record("dsv41_flash_dspark", 4, "add", 0.1120)) + \
        petit_layer.record_rows(record("dsv41_flash_dspark", 4, "fused-add", 0.1100))
    res = [r for r in petit_layer.project_step(rows, **STEP) if r["profile"] == "dsv41_flash"]
    assert len(res) == 1 and res[0]["delta_us"] == -1.4
    assert res[0]["draft_delta_us"] == -2.0
    assert res[0]["step_delta_ms"] == round((40 * -1.4 + 3 * -2.0) / 1000, 3)


def test_stage_marks_wrap_the_c3_combine_when_present(monkeypatch):
    import types
    for with_c3 in (False, True):
        mod = types.ModuleType(f"fake_mega_moe_{with_c3}")

        class Adapter:
            pass
        Adapter.__module__ = mod.__name__
        mod.MegaMoESolutionAdapter = Adapter
        for name in ("MegaMoEStage1", "MegaMoEStage2", "MegaMoECombine") + (("MegaMoECombineResidual",) if with_c3 else ()):
            setattr(mod, name, object())
        pkg = types.ModuleType("lib.moe.rocm.mega_moe")
        pkg.MegaMoESolutionAdapter = Adapter
        monkeypatch.setitem(sys.modules, mod.__name__, mod)
        for parent in ("lib", "lib.moe", "lib.moe.rocm"):
            monkeypatch.setitem(sys.modules, parent, types.ModuleType(parent))
        monkeypatch.setitem(sys.modules, "lib.moe.rocm.mega_moe", pkg)
        monkeypatch.setattr(sys.modules["lib.moe.rocm"], "mega_moe", pkg, raising=False)
        monkeypatch.setattr(sys.modules["lib.moe"], "rocm", sys.modules["lib.moe.rocm"], raising=False)
        monkeypatch.setattr(sys.modules["lib"], "moe", sys.modules["lib.moe"], raising=False)
        petit_layer.install_stage_marks()
        assert isinstance(mod.MegaMoECombine, petit_layer._MarkedLaunch)
        assert hasattr(mod, "MegaMoECombineResidual") == with_c3
        if with_c3:
            assert isinstance(mod.MegaMoECombineResidual, petit_layer._MarkedLaunch)
    # a TokenSpeed with the fused stage-1 + stage-2 launch: it is marked as s1 and closes s2
    mod = types.ModuleType("fake_mega_moe_fused")

    class FusedAdapter:
        pass
    FusedAdapter.__module__ = mod.__name__
    mod.MegaMoESolutionAdapter = FusedAdapter
    for name in ("MegaMoEStage1", "MegaMoEStage1Early", "MegaMoEStage2", "MegaMoEStage12", "MegaMoEStage12Combine",
                 "MegaMoECombine"):
        setattr(mod, name, object())
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    sys.modules["lib.moe.rocm.mega_moe"].MegaMoESolutionAdapter = FusedAdapter
    petit_layer.install_stage_marks()
    fused = mod.MegaMoEStage12
    assert isinstance(fused, petit_layer._MarkedLaunch)
    assert (fused._before, fused._after) == ("petit.s1", "petit.s2")
    # the stage-1 launch with the prompt rows' early stage two opens s1 as MegaMoEStage1 does (MegaMoEStage2 opens s2)
    early = mod.MegaMoEStage1Early
    assert isinstance(early, petit_layer._MarkedLaunch)
    assert (early._before, early._after) == ("petit.s1", None)
    one = mod.MegaMoEStage12Combine
    assert (one._before, one._after) == ("petit.s1", ("petit.s2", "petit.comb", "petit.comb_end"))
    # its launch records the four points in stream order
    marks = []
    monkeypatch.setattr(petit_layer.Stages, "mark", marks.append)

    class Kernel:
        def __getitem__(self, grid):
            return lambda *a, **k: marks.append("launch")
    petit_layer._MarkedLaunch(Kernel(), "petit.s1", one._after)[(1,)]()
    assert marks == ["petit.s1", "launch", "petit.s2", "petit.comb", "petit.comb_end"]


# --- --hops / --hop-table (TOKENSPEED_PETIT_TRACE): synthetic traces, no GPU ---

import numpy as np  # noqa: E402

import petit_hops  # noqa: E402

THETA0, THETA1, X_TICKS, TURN = 1000.0, 1100.0, 150.0, 2.0  # rank 1's clock offset before/after; one-way hop


def _theta(t0):
    """Rank 1 minus rank 0 ticks at rank-0 time t0 (linear between the two ping medians)."""
    tb, ta = 10000 + 31.5 * 10, 90000 + 31.5 * 10
    return THETA0 + (t0 - tb) / (ta - tb) * (THETA1 - THETA0)


def _synthetic(ws=2, slots=(5, 6)):
    rings = [np.zeros((8, 3, 256, 16), dtype="<u8") for _ in range(ws)]
    pings = [np.zeros((2, 8, 64, 2), dtype="<u8") for _ in range(ws)]
    for phase, start in ((0, 10000), (1, 90000)):
        for i in range(64):
            send = start + i * 10
            for r in range(1, ws):
                seen_r = send + X_TICKS + _theta(send + X_TICKS)
                pings[0][phase, r, i] = (send, send + 2 * X_TICKS + TURN)
                pings[r][phase, r, i] = (round(seen_r), round(seen_r + TURN))
    for call, slot in enumerate(slots):
        t = 20000 + call * 10000
        for r in range(ws):
            lag = 50 * r  # rank r enters 0.5 us later
            def put(kernel, row, site, t0):
                rings[r][slot, kernel, row, site] = round(t0 + (_theta(t0) if r else 0))
            for row in range(4):
                put(0, row, 0, t + lag)
                put(0, row, 14, t + lag + 1)
                put(0, row, 12, t + lag + 2000)
            for site, d in ((1, 10), (2, 110), (3, 160), (4, 260), (5, 300)):
                put(0, 0, site, t + lag + d)
            put(0, 1, 2, t + lag + 310); put(0, 1, 3, t + lag + 410); put(0, 1, 5, t + lag + 700)
            put(0, 2, 2, t + lag + 310); put(0, 2, 3, t + lag + 420)
            put(0, 3, 8, t + lag + 320); put(0, 3, 9, t + lag + 800)
            put(0, 3, 10, t + lag + 1800); put(0, 3, 11, t + lag + 1900)
            put(1, 0, 0, t + lag + 2300); put(1, 0, 2, t + lag + 2400); put(1, 0, 3, t + lag + 2900)
            put(1, 0, 4, t + lag + 2950)
            for site, d in ((0, 3000), (1, 3010), (2, 3100), (4, 3300), (5, 3400)):
                put(2, 0, site, t + lag + d)
    return [ring.tobytes() + ping.tobytes() for ring, ping in zip(rings, pings)]


def test_hops_decode_layout_matches_tokenspeed_trace_offsets():
    buf = _synthetic()[0]
    assert len(buf) == petit_hops.TRACE_BYTES == 8 * 3 * 256 * 16 * 8 + 2 * 8 * 64 * 2 * 8
    ring, ping = petit_hops.decode(buf)
    words = np.frombuffer(buf, dtype="<u8")
    # TraceOffset(slot, kernel, row, site) = base + (((slot*3 + kernel)*256 + row)*16 + site)*8
    assert ring[5, 0, 0, 3] == words[((5 * 3 + 0) * 256 + 0) * 16 + 3] != 0
    assert ring[6, 2, 0, 5] == words[((6 * 3 + 2) * 256 + 0) * 16 + 5] != 0
    # TracePingStampOffset(phase, peer, it, which) after the ring
    assert ping[1, 1, 7, 1] == words[8 * 3 * 256 * 16 + ((1 * 8 + 1) * 64 + 7) * 2 + 1]
    with pytest.raises(ValueError):
        petit_hops.decode(buf[:-8])


def test_hops_ping_gives_x_and_offset():
    bufs = _synthetic()
    _, p0 = petit_hops.decode(bufs[0])
    _, p1 = petit_hops.decode(bufs[1])
    f = petit_hops.ping_fit(p0, p1, 1, 0)
    assert f["n"] == 64 and all(abs(x - X_TICKS) <= 1 for x in f["x_ticks"])
    assert abs(f["theta"] - _theta(f["t0"] + X_TICKS)) <= 1


def test_hops_offset_interpolation():
    off = {"before": (0.0, 1000.0), "after": (100000.0, 1100.0), "x_ticks": []}
    out = petit_hops.to_rank0(np.array([50000 + 1050.0, 0.0]), off)
    assert abs(out[0] - 50000) < 0.1 and np.isnan(out[1])
    same = petit_hops.to_rank0(np.array([7.0]), {"before": (0.0, 0.0), "after": (1.0, 0.0)})
    assert same[0] == 7.0


def test_hops_chain_reconstruction():
    h = petit_hops.analyze(_synthetic(), [2, 2])
    assert h["calls"] == 2 and h["slots"] == [5, 6] and h["ranks"] == 2
    med = {k: [None if a is None else round(a["median"], 2) for a in v] for k, v in h["chain_us"].items()}
    assert med["stamp_cost"] == [0.01, 0.01, 0.01]
    assert med["hop1_admit"][:2] == [1.0, 1.0] and med["s13_counts"][0] == 0.5
    assert med["hop2_countdone"][0] == 1.0 and med["s15_plan"][0] == 0.4
    assert med["hop3_planready"][0] == 1.05 and med["push_chain"][0] == 2.9
    assert med["hop4_payload"][0] == 4.8 and med["tile"][0] == 10.0 and med["epilogue"][0] == 1.0
    assert med["s1_to_s2"][0] == 3.0 and med["w2_tile"][0] == 5.0
    assert med["w2_writeback"][0] == 0.5  # stage 2 site 4 - site 3: the route returns issued
    assert med["combine_barrier"][0] == 0.9 and med["hop5_epoch"][0] == 2.0 and med["reduce"][0] == 1.0
    assert abs(med["launch_skew"][2] - 0.5) <= 0.02  # rank 1's later entry, after clock alignment
    assert abs(med["push_to_payload"][2] - 3.9) <= 0.02  # rank 0's PlanReady seen -> rank 0's payload seen
    assert abs(med["call"][2] - 34.5) <= 0.02
    assert abs(h["x_us"]["median"] - 1.5) <= 0.01
    # site 3: the owner at 1.6 us and two producers at 4.1, 4.2 us
    assert h["sites_us_from_call_start"]["0"]["stage1"]["3"]["median"] == pytest.approx(4.1)
    json.dumps(h)  # the hops section is JSON as written
    table = petit_hops.hop_table(h)
    # the chain, then push_chain_last (sites 3 and 5 are stamped here; sites 7 and 9 of one CTA are not)
    assert table.count("\n") == len(petit_hops.CHAIN) + 3 and "| hop2_countdone | 1.00 [1.00, 1.00]" in table
    assert "\n| push_chain_last | " in table


def test_hops_refuses_without_the_switch(monkeypatch):
    env = {"TOKENSPEED_PETIT_TRACE": "0"}
    with pytest.raises(SystemExit):
        petit_layer.hop_switch(env)
    env = {}
    petit_layer.hop_switch(env)
    assert env["TOKENSPEED_PETIT_TRACE"] == "1"
    with pytest.raises(SystemExit):
        petit_layer.hop_module(object())  # a TokenSpeed without the trace
    traced = type("M", (), {"kPetitTrace": True, "MegaMoETracePingRun": staticmethod(lambda *a: 0)})
    petit_layer.hop_module(traced)
    base = ["--ts-src", "/ts", "--out", "o.json", "--profile", "x", "--tokens", "1", "--hops"]
    with pytest.raises(SystemExit):
        petit_layer.parse_args(base)  # --mode both
    with pytest.raises(SystemExit):
        petit_layer.parse_args(base + ["--mode", "graph", "--candidates", "all"])
    a = petit_layer.parse_args(base + ["--mode", "graph", "--layers", "40"])
    assert a.hops and a.hop_clock_mhz == 100.0


def test_hop_table_cli(tmp_path, capsys):
    h = petit_hops.analyze(_synthetic(), [2, 2])
    record = {"profile": {"name": "dsv41_flash"}, "petit_switches": {"TOKENSPEED_PETIT_TRACE": "1"},
              "results": [{"tokens_per_gpu": 6, "active_ranks": 1, "hops": h}, {"tokens_per_gpu": 0}]}
    path = tmp_path / "h.json"
    path.write_text(json.dumps(record))
    assert petit_layer.main(["--hop-table", str(path)]) == 0
    out = capsys.readouterr().out
    assert "tokens/GPU=6" in out and "| tile | 10.00 [10.00, 10.00]" in out and out.count("###") == 1


def test_hops_drop_stale_stamps_of_an_older_call():
    ring = np.zeros((8, 3, 256, 16), dtype="<u8")
    ring[2, 0, :4, 0] = 900_000 + np.arange(4)       # the slot's latest call: CTAs 0-3 enter at ~900000
    ring[2, 0, :4, 12] = 902_000
    ring[2, 0, 7, 9] = 100_000                       # CTA 7's tile stamp from the call 8 calls earlier
    ring[2, 0, 3, 9] = 900_500                       # CTA 3's tile stamp from the latest call
    ring[2, 2, 0, 4] = 903_000
    out = petit_hops.drop_stale(ring)
    assert out[2, 0, 7, 9] == 0 and out[2, 0, 3, 9] == 900_500 and out[2, 2, 0, 4] == 903_000
    assert (out[2, 0, :4, 0] == ring[2, 0, :4, 0]).all() and ring[2, 0, 7, 9] == 100_000  # a copy


def test_hop_table_site_gap_row():
    """The site 7 -> 9 gap per rank from the site medians, blank where a rank has no tile."""
    import petit_hops
    sites = {"0": {"stage1": {"7": {"median": 13.0}, "9": {"median": 15.5}}},
             "1": {"stage1": {"7": {"median": 12.0}}}}
    hops = {"ranks": 2, "sites_us_from_call_start": sites}
    assert petit_hops.site_gap(hops, "stage1", 7, 9) == [2.5, None]
    hops.update({"chain_us": {k: [None, None, None] for k in petit_hops.CHAIN}, "x_us": None, "x_us_by_peer": [None]})
    row = [l for l in petit_hops.hop_table(hops).splitlines() if l.startswith("| site7_to_9 |")]
    assert row and row[0].startswith("| site7_to_9 | 2.50 |  | 2.50 |")


def test_hop_table_push_chain_last_row():
    """The busiest producer's push chain per rank from the site maxima (site 5 max - site 3 max)."""
    import petit_hops
    sites = {"0": {"stage1": {"3": {"median": 38.0, "max": 38.8}, "5": {"median": 58.4, "max": 133.5}}},
             "1": {"stage1": {"3": {"median": 30.0, "max": 31.0}}}}
    hops = {"ranks": 2, "sites_us_from_call_start": sites}
    assert petit_hops.site_gap(hops, "stage1", 3, 5, "max") == [94.7, None]
    assert petit_hops.site_gap(hops, "stage1", 3, 5) == [20.4, None]
    with pytest.raises(ValueError):
        petit_hops.site_gap(hops, "stage1", 3, 5, "min")
    hops.update({"chain_us": {k: [None, None, None] for k in petit_hops.CHAIN}, "x_us": None, "x_us_by_peer": [None]})
    row = [l for l in petit_hops.hop_table(hops).splitlines() if l.startswith("| push_chain_last |")]
    assert row and row[0].startswith("| push_chain_last | 94.70 |  | 94.70 |")
    assert "| push_chain_last | 94.70 |" in petit_hops.hop_summary([("a", hops)]).splitlines()


def test_hop_summary_columns():
    """--hop-summary puts each run's max-over-ranks medians side by side, with the site gap and X."""
    import petit_hops
    chain = {k: [None, None, {"median": 1.0, "min": 1.0, "max": 1.0}] for k in petit_hops.CHAIN}
    sites = {"0": {"stage1": {"7": {"median": 13.0}, "9": {"median": 15.5}}}}
    h = {"ranks": 2, "chain_us": chain, "x_us": {"median": 0.5}, "sites_us_from_call_start": sites}
    out = petit_hops.hop_summary([("a 6/1", h)]).splitlines()
    assert out[0] == "| interval | a 6/1 |"
    assert "| call | 1.00 |" in out and "| site7_to_9 | 2.50 |" in out and "| X | 0.50 |" in out


def test_hop_table_and_summary_read_a_record_decoded_before_w2_writeback():
    """A kept --hops record written before CHAIN gained w2_writeback prints as it did (no row for it), and beside a
    newer record in --hop-summary its cell is empty."""
    import petit_hops
    old = {k: [None, None, {"median": 1.0, "min": 1.0, "max": 1.0}] for k in petit_hops.CHAIN if k != "w2_writeback"}
    new = dict(old, w2_writeback=[None, None, {"median": 2.0, "min": 2.0, "max": 2.0}])
    h_old = {"ranks": 2, "chain_us": old, "x_us": None, "x_us_by_peer": [None], "sites_us_from_call_start": {}}
    h_new = dict(h_old, chain_us=new)
    t_old, t_new = petit_hops.hop_table(h_old), petit_hops.hop_table(h_new)
    assert "w2_writeback" not in t_old and "| w2_writeback | " in t_new
    assert t_new.count("\n") == t_old.count("\n") + 1
    assert "w2_writeback" not in petit_hops.hop_summary([("old", h_old)])
    assert "| w2_writeback |  | 2.00 |" in petit_hops.hop_summary([("old", h_old), ("new", h_new)]).splitlines()


def test_rows_name_the_recorded_layer_kind_and_plan() -> None:
    """--rows (r2-place-rec): count_layer, count_kind and placement_sha256 key one layer's load across plans, and
    per_rank_spread is the slowest over the fastest rank of a repetition."""
    timing = {"graph": {"per_repetition": [{"max_over_ranks_median_ms": 2.0, "max_over_ranks_min_ms": 1.9,
                                            "max_over_ranks_max_ms": 2.1, "per_rank_median_ms": [1.0, 2.0]}]}}
    base = {"profile": {"name": "dsv41_flash"}, "tokenspeed": {"commit": "c", "test": {"sha256": "t"}},
            "results": [{"tokens_per_gpu": 960, "pass": True, "timing_ms": timing}]}
    placed = dict(base, args={"routing": "counts", "count_layer": 10, "count_kind": "decode", "placement": "p.pt"},
                  routing_inputs={"placement": {"p.pt": "ab" * 32}})
    row = petit_layer.record_rows(placed, "x.json")[0]
    assert (row["count_layer"], row["count_kind"], row["placement_sha256"]) == (10, "decode", "ab" * 32)
    assert row["routing"] == "counts-L10-decode-placed" and row["per_rank_spread"] == 2.0
    trivial = petit_layer.record_rows(dict(base, args={"routing": "counts", "count_layer": 10}))[0]
    assert (trivial["count_kind"], trivial["placement_sha256"]) == ("all", "none")
    other = petit_layer.record_rows(dict(base, args={"routing": "uniform"}))[0]
    assert (other["count_layer"], other["placement_sha256"]) == ("", "")
    assert set(row) <= set(petit_layer.ROW_FIELDS)


def _balance_record(s1, s2, comb, dest, call_ms, layer=0, placement=None):
    """A one-repetition --stages record of len(s1) ranks (us) with its routing summary."""
    def cell(i):
        net = {"prep": 0.0, "s1": s1[i] * 1e-3, "s2": s2[i] * 1e-3, "comb": comb[i] * 1e-3, "post": 0.0}
        return {"stage_net_ms": net, "stage_sum_net_ms": sum(net.values()), "unmarked_call_ms": call_ms,
                "closure_ratio": 1.0}
    reps = [{"per_rank": [cell(i) for i in range(len(s1))], "max_over_ranks": cell(0)}]
    return {"args": {"count_layer": layer, "count_kind": "decode", "placement": placement}, "world_size": len(s1),
            "profile": {"top_k": 1},
            "results": [{"tokens_per_gpu": 2, "routing": {"routes_by_source_rank_to_destination_rank": dest},
                         "timing_ms": {"graph": {"max_over_ranks_ms": {"median": call_ms}}},
                         "stages_ms": {"graph": {"closure_per_repetition": reps}}}]}


def test_stage_balance_runs_fit_and_prediction(tmp_path, capsys) -> None:
    # two ranks: rank 1 does 30 us more s2 and waits 0 in Combine; rank 0 waits 30 us
    rec = _balance_record([100.0, 100.0], [50.0, 80.0], [40.0, 10.0], [[1, 3], [1, 3]], 0.190)
    (r,) = petit_layer.stage_balance_runs(rec, hot_rows=[1.0, 3.0])
    assert r["routes"] == [2, 6] and r["w"] == [150.0, 180.0] and r["slowest"] == 1
    assert r["imbalance_us"] == pytest.approx(15.0) and r["comb_own"] == pytest.approx(10.0)
    assert r["call_us"] == pytest.approx(190.0) and r["balanced_us"] == pytest.approx(175.0)
    # expected loads: expert 0 holds half the routes on two slots (replicas), the others a quarter each
    routes, hot = petit_layer.rank_loads([0.5, 0.25, 0.25], [0, 1, 0, 2], 2, 8.0)
    assert routes == [4.0, 4.0] and hot == [2.0, 2.0]
    routes, hot = petit_layer.rank_loads([0.5, 0.25, 0.25], [0, 1, 2], 1, 8.0)   # one slot a rank: no replica
    assert routes == [4.0, 2.0, 2.0] and hot == [4.0, 2.0, 2.0]
    # the fit recovers y = 5 + 2 routes + 3 hot exactly; the prediction sums the stages' fits per rank
    pts = [(x, h, 5 + 2 * x + 3 * h) for x, h in ((1, 0), (2, 1), (4, 1), (3, 5), (7, 2))]
    ft = petit_layer.fit_stage(pts)
    assert (ft["a"], ft["b"], ft["c"], ft["r2"], ft["n"]) == pytest.approx((5.0, 2.0, 3.0, 1.0, 5))
    assert petit_layer.fit_stage(pts[:3]) is None
    pb = petit_layer.predict_balance([ft, ft], [1.0, 3.0], [0.0, 0.0])
    assert (pb["w_max"], pb["w_mean"], pb["imbalance_us"]) == pytest.approx((22.0, 18.0, 4.0))
    # drawn steps: with every route on one expert, its two replicas split them per route (about half each) or by
    # source rank (each source to its own replica: exactly half)
    torch = pytest.importorskip("torch")
    w = torch.tensor([1.0, 1e-9, 1e-9])
    gen = torch.Generator().manual_seed(0)
    routes, hot = petit_layer.step_draw_loads(w, [0, 1, 0, 2], 2, 500, 2, 1, gen, "source")
    assert routes == [500, 500] and hot == [500, 500]
    routes, hot = petit_layer.step_draw_loads(w, [0, 1, 0, 2], 2, 500, 2, 1, gen, "route")
    assert sum(routes) == 1000 and abs(routes[0] - 500) < 100
    # the command line over a record and its counts
    count = torch.ones((1, 2), dtype=torch.int64)
    count[0, 1] = 3
    torch.save({"logical_count": count, "step_kinds": ["decode", "prefill"],
                "logical_count_by_step_kind": torch.stack([count, count])}, tmp_path / "r-DP0.expert-load.pt")
    paths = []
    dests = ([[1, 3], [1, 3]], [[2, 2], [1, 3]], [[1, 3], [2, 2]], [[0, 4], [2, 2]])
    for i, ((a2, b2), dest) in enumerate(zip(((50.0, 80.0), (60.0, 70.0), (40.0, 90.0), (55.0, 75.0)), dests)):
        p = tmp_path / f"L{i}.json"
        p.write_text(json.dumps(_balance_record([100.0, 100.0 + i], [a2, b2], [40.0, 10.0], dest, 0.190)))
        paths.append(str(p))
    out_json = tmp_path / "bal.json"
    assert petit_layer.main(["--stage-balance", *paths, "--counts", str(tmp_path), "--count-kind", "decode",
                             "--json-out", str(out_json)]) == 0
    text = capsys.readouterr().out
    assert "| none | graph | 2 | 4 |" in text and "| s2 | 8 |" in text
    doc = json.loads(out_json.read_text())
    assert len(doc["runs"]) == 4 and doc["runs"][0]["hot"] == [1.0, 3.0] and set(doc["fits"]) == {"s1", "s2"}
    # predictions: the identity and a swapped permutation, expected and drawn, with the per-layer table
    torch.save({"physical_to_logical_map": torch.tensor([[1, 0]])}, tmp_path / "swap.pt")
    assert petit_layer.main(["--stage-balance", *paths, "--counts", str(tmp_path), "--count-kind", "decode",
                             "--predict", "id=none", "--predict", f"swap={tmp_path / 'swap.pt'}", "--predict-tokens", "8",
                             "--predict-steps", "2", "--per-layer", "--json-out", str(out_json)]) == 0
    text = capsys.readouterr().out
    pred = {p["name"]: p for p in json.loads(out_json.read_text())["predictions"]}
    # one slot a rank: rank loads 0.25 / 0.75 of 8 x 2 x 1 routes -> busiest/mean 1.5 either way round
    assert pred["id"]["per_layer"][0]["expected_busiest_over_mean"] == pytest.approx(1.5)
    assert pred["swap"]["slots"] == 2 and "drawn_busiest_over_mean" in pred["swap"]["per_layer"][0]
    assert "| layer | id | swap |" in text
    # a record of two token counts: each result's busiest-expert rows are its own count's
    two = json.loads(Path(paths[0]).read_text())
    second = json.loads(json.dumps(two["results"][0]))
    second["tokens_per_gpu"] = 2 * two["results"][0]["tokens_per_gpu"]
    two["results"] = [two["results"][0], second]
    (tmp_path / "two.json").write_text(json.dumps(two))
    assert petit_layer.main(["--stage-balance", str(tmp_path / "two.json"), "--counts", str(tmp_path),
                             "--json-out", str(out_json)]) == 0
    capsys.readouterr()
    runs = json.loads(out_json.read_text())["runs"]
    assert [r["tokens"] for r in runs] == [2, 4] and runs[1]["hot"] == [2 * h for h in runs[0]["hot"]]
    # the predicted steps' rows a rank are an input, not a default
    with pytest.raises(SystemExit):
        petit_layer.main(["--stage-balance", *paths, "--counts", str(tmp_path), "--predict", "id=none"])
    assert "--predict needs --predict-tokens" in capsys.readouterr().err


def test_push_tasks_follow_petit_producer_assignment() -> None:
    # 2 destinations x 4 local experts of one source rank
    rows = [[3, 0, 70, 1], [5, 64, 2, 0]]
    # generic geometry (not 56): producer p serves destination p % 2, tasks p, p + P, ... below 8
    assert petit_layer.push_tasks(rows, 4) == [[3, 70], [5, 2], [0, 1], [64, 0]]
    # the pipelined copy splits experts of 64 rows or more over the destination's 2 producers
    assert petit_layer.push_tasks(rows, 4, split=True) == [[3, 35], [5, 32, 2], [0, 35, 1], [32, 0]]
    # 56 producers always split; producer p is destination p % 2's worker p // 2 of 28
    tasks = petit_layer.push_tasks(rows, 56)
    assert len(tasks) == 56 and sum(map(sum, tasks)) == sum(map(sum, rows))
    assert tasks[0] == [3, 2] and tasks[2] == [0, 3] and tasks[1] == [5, 2] and tasks[6] == [3, 1]
    assert petit_layer.push_tasks(rows, 56, split=True) == tasks


def test_push_steps_default_against_pipelined() -> None:
    # 8 waves: lists below 16 rows go one row at a time by default, one a wave pipelined
    assert petit_layer.push_steps([7, 0, 20, 249], 8) == dict(default=7 + 3 + 32, pipelined=1 + 3 + 32,
                                                              lists=3, rows=276)
    assert petit_layer.push_steps([], 4) == dict(default=0, pipelined=0, lists=0, rows=0)


def test_push_chain_cli(tmp_path, capsys) -> None:
    torch = pytest.importorskip("torch")
    counts = torch.ones((2, 16), dtype=torch.int64)
    counts[1, 5] = 1000  # one hot expert in layer 1
    torch.save({"logical_count": counts, "step_kinds": ["decode", "prefill"],
                "logical_count_by_step_kind": torch.stack([counts, counts * 0])}, tmp_path / "r-DP0.expert-load.pt")
    argv = ["--push-chain", "--counts", str(tmp_path), "--count-kind", "decode", "--count-layer", "1",
            "--case", "64:8:2", "--case", "64:56:2", "--ranks", "2", "--experts", "16", "--top-k", "2",
            "--steps", "3", "--seed", "0"]
    assert petit_layer.main(argv) == 0
    out = capsys.readouterr().out.strip().splitlines()
    assert len(out) == 4 and out[0].startswith("| layer | rows a rank | producers | waves |")
    cells = [line.strip("|").split("|") for line in out[2:]]
    assert [c[0].strip() for c in cells] == ["1", "1"]
    assert [c[2].strip() for c in cells] == ["8", "56"]
    # the hot expert's rows go one a wave in both copies at 8 producers, split over 4 producers pipelined
    default, pipelined = int(cells[0][6]), int(cells[0][7])
    assert pipelined < default
    with pytest.raises(SystemExit):
        petit_layer.main(argv[:-8] + ["--case", "64:7:2"])
    for drop in ("--ranks", "--experts", "--top-k"):  # the model and its expert parallelism are inputs, no default
        i = argv.index(drop)
        with pytest.raises(SystemExit) as stop:
            petit_layer.main(argv[:i] + argv[i + 2:])
        assert stop.value.code == 2
        assert f"the following arguments are required: {drop}" in capsys.readouterr().err


def test_call_producers_from_launch_choice_or_variant_key() -> None:
    class Old:  # a tree with MegaMoeConfig.launch_choice
        def launch_choice(self, count):
            return ("cta56" if count >= 512 else "cta192", "m64w8")

    class New:  # TokenSpeed 14895901: variant_key only
        def variant_key(self, count):
            return ("cta56" if count >= 512 else "cta192", "m64w8/f12", "i32", "i32")

    for cfg in (Old(), New()):
        assert petit_layer.call_producers(cfg, 466) == 192 and petit_layer.call_producers(cfg, 582) == 56


def test_shared_expert_arguments_and_labels():
    base = ["--ts-src", "/ts", "--out", "o.json", "--tokens", "1"]
    assert petit_layer.parse_args(base + ["--profile", "x"]).shared_expert == "none"
    assert petit_layer.parse_args(base + ["--profile", "dsv41_flash", "--shared-expert", "fork"]).shared_expert == "fork"
    # the placed profile (384 experts on 416 slots) is the same target layer, so its shared expert is the model's
    assert petit_layer.parse_args(base + ["--profile", "dsv41_flash_r32", "--shared-expert", "fork",
                                          "--router-standin"]).shared_expert == "fork"
    for bad in (["--profile", "dsv41_flash", "--shared-expert", "x"],
                ["--profile", "dsv41_flash_dspark", "--shared-expert", "fork"],  # the target's shared expert only
                ["--profile", "dsv41_flash_r64", "--shared-expert", "fork"],
                ["--profile", "dsv41_flash", "--shared-expert", "serial", "--post", "add"]):  # it adds itself
        with pytest.raises(SystemExit):
            petit_layer.parse_args(base + bad)
    assert "shared_expert" in petit_layer.ROW_FIELDS
    sw = {"TOKENSPEED_PETIT_COMBINE_REDUCERS": "128"}
    assert petit_layer.run_label(sw, shared="fork") == "COMBINE_REDUCERS=128;shared=fork"
    assert petit_layer.run_label({}, shared="serial") == "shared=serial"
    assert petit_layer.run_label(sw) == petit_layer.run_label(sw, shared="none") == "COMBINE_REDUCERS=128"
    record = {"args": {"shared_expert": "fork"}, "profile": {"name": "p"}, "world_size": 8,
              "petit_switches": sw, "tokenspeed": {"test": {"sha256": "s"}},
              "results": [{"tokens_per_gpu": 466, "pass": True, "timing_ms": {"graph": {"per_repetition": [
                  {"max_over_ranks_median_ms": 1.0, "max_over_ranks_min_ms": 1.0, "max_over_ranks_max_ms": 1.0,
                   "per_rank_median_ms": [1.0]}]}}}]}
    row = petit_layer.record_rows(record, "x.json")[0]
    assert row["shared_expert"] == "fork" and row["petit_switches"] == "COMBINE_REDUCERS=128;shared=fork"
    record["args"] = {}
    assert petit_layer.record_rows(record, "x.json")[0]["shared_expert"] == "none"


def test_shared_expert_chain_forks_before_the_call_and_adds_after_the_join():
    torch = pytest.importorskip("torch")
    events = []

    class Fork:  # TokenSpeed's StreamFork protocol: scope(enable, fork_in_hip_graph) -> branch(); join at exit
        class _Scope:
            def __init__(self, kw):
                self.kw = kw

            def __enter__(self):
                events.append(("scope", self.kw))
                return self

            def __exit__(self, *exc):
                events.append("join")

            def branch(self):
                outer = self

                class _Branch:
                    def __enter__(self):
                        events.append("branch")

                    def __exit__(self, *exc):
                        events.append("branch-end")
                return _Branch()

        def scope(self, **kw):
            return Fork._Scope(kw)

    routed = torch.randn(3, 8).to(torch.bfloat16)
    x = torch.randn(3, 8).to(torch.bfloat16)

    def fn():
        events.append("petit")
        return routed

    def mlp(t):
        events.append("shared")
        return t * 2

    out = torch.empty(3, 8, dtype=torch.bfloat16)
    assert petit_layer.with_shared_expert(fn, "none", mlp, x, out) is fn
    got = petit_layer.with_shared_expert(fn, "fork", mlp, x, out, Fork())()
    assert got is routed and torch.equal(out, routed + x * 2)
    assert events == [("scope", {"enable": True, "fork_in_hip_graph": True}), "branch", "shared", "branch-end",
                      "petit", "join"]
    events.clear()
    out2 = torch.empty(3, 8, dtype=torch.bfloat16)
    assert petit_layer.with_shared_expert(fn, "serial", mlp, x, out2)() is routed
    assert events == ["petit", "shared"] and torch.equal(out2, out)
    events.clear()
    # a rank with no rows runs the call (a collective) alone, as the model's _forward_shared_experts returns None
    empty = x[:0]
    assert petit_layer.with_shared_expert(fn, "fork", mlp, empty, out[:0], Fork())() is routed
    assert events == ["petit"]
    events.clear()
    check = petit_layer.with_shared_expert_check(fn, mlp, x, out)
    assert check == {"rows": 3, "equals_one_stream": True, "finite": True} and events == ["petit", "shared"]
    events.clear()
    assert petit_layer.with_shared_expert_check(fn, mlp, empty, out[:0])["equals_one_stream"]
    assert events == ["petit"]  # the collective still runs on a rank with no rows
    bad = out.clone()
    bad[0, 0] += 1
    assert not petit_layer.with_shared_expert_check(fn, mlp, x, bad)["equals_one_stream"]
    with pytest.raises(ValueError):
        petit_layer.with_shared_expert(fn, "fork", mlp, x, out)  # fork needs a StreamFork
    with pytest.raises(ValueError):
        petit_layer.with_shared_expert(fn, "x", mlp, x, out)
    with pytest.raises(ValueError):
        petit_layer.with_shared_expert(fn, "fork-join-main", mlp, x, out)  # it forks too
    # fork-join-main: eager (not capturing; no device here) keeps the branch first
    events.clear()
    out3 = torch.empty(3, 8, dtype=torch.bfloat16)
    assert petit_layer.with_shared_expert(fn, "fork-join-main", mlp, x, out3, Fork())() is routed
    assert events == [("scope", {"enable": True, "fork_in_hip_graph": True}), "branch", "shared", "branch-end",
                      "petit", "join"] and torch.equal(out3, out)


def test_shared_expert_fork_join_main_issues_the_call_before_the_branch_under_capture(monkeypatch):
    """--shared-expert fork-join-main under graph capture: the call, then the branch (from the scope's entry), then
    the join and the add (r2-join's first form of TokenSpeed's switch); the sum is fork's."""
    torch = pytest.importorskip("torch")
    events = []

    class Fork:
        class _Scope:
            def __enter__(self):
                events.append("scope")
                return self

            def __exit__(self, *exc):
                events.append("join")

            def branch(self):
                class _Branch:
                    def __enter__(self):
                        events.append("branch")

                    def __exit__(self, *exc):
                        events.append("branch-end")
                return _Branch()

        def scope(self, **kw):
            assert kw == {"enable": True, "fork_in_hip_graph": True}
            return Fork._Scope()

    routed = torch.randn(3, 8).to(torch.bfloat16)
    x = torch.randn(3, 8).to(torch.bfloat16)

    def fn():
        events.append("petit")
        return routed

    def mlp(t):
        events.append("shared")
        return t * 2

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)   # no device in the CPU tests (no-gpu-run)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    out = torch.empty(3, 8, dtype=torch.bfloat16)
    assert petit_layer.with_shared_expert(fn, "fork-join-main", mlp, x, out, Fork())() is routed
    assert events == ["scope", "petit", "branch", "shared", "branch-end", "join"]
    assert torch.equal(out, routed + x * 2)
    events.clear()
    out2 = torch.empty(3, 8, dtype=torch.bfloat16)
    petit_layer.with_shared_expert(fn, "fork", mlp, x, out2, Fork())()  # fork keeps the branch first under capture
    assert events == ["scope", "branch", "shared", "branch-end", "petit", "join"] and torch.equal(out2, out)
    assert petit_layer.parse_args(["--ts-src", "/ts", "--out", "o.json", "--tokens", "1", "--profile", "dsv41_flash",
                                   "--shared-expert", "fork-join-main"]).shared_expert == "fork-join-main"
    assert petit_layer.run_label({}, shared="fork-join-main") == "shared=fork-join-main"


def test_hops_combine_ctas_split_retired_from_reducers():
    """TOKENSPEED_PETIT_COMBINE_REDUCERS: a combine CTA with its tickets added (site 2) but no reduce (site 5) left
    the launch at site 2; combine_ctas counts and times both kinds per rank (us from the call's start)."""
    bufs = _synthetic()
    h = petit_hops.analyze(bufs, [2, 2])
    c = h["combine_ctas"]
    # the synthetic call has one combine CTA (row 0) that reduces: no CTA retires
    assert c["0"]["retired_per_call"]["median"] == 0 and c["0"]["reducers_per_call"]["median"] == 1
    assert c["0"]["retire_us"] is None and c["0"]["reducer_done_us"]["median"] == pytest.approx(34.0)
    # add a retiring CTA (row 200: site 2 only, 5 us before the reducer's site 2) on rank 0 of both calls
    ring, ping = petit_hops.decode(bufs[0])
    ring = ring.copy()
    for slot in (5, 6):
        ring[slot, 2, 200, 1] = ring[slot, 2, 0, 1]
        ring[slot, 2, 200, 2] = ring[slot, 2, 0, 2] - 500
    bufs[0] = ring.tobytes() + ping.tobytes()
    c = petit_hops.analyze(bufs, [2, 2])["combine_ctas"]
    assert c["0"]["retired_per_call"]["median"] == 1 and c["0"]["retired_per_call"]["n"] == 2
    assert c["0"]["retire_us"]["median"] == pytest.approx(26.0)
    assert c["0"]["reducer_tickets_added_us"]["median"] == pytest.approx(31.0)
    assert c["0"]["reducer_peers_seen_us"]["median"] == pytest.approx(33.0)
    assert c["1"]["retired_per_call"]["median"] == 0
    table = petit_hops.combine_table({"combine_ctas": c})
    assert table.splitlines()[0].startswith("| rank | CTAs retired a call |") and table.count("\n") == 3
    assert "| 0 | 1 [1, 1] | 26.00 [26.00, 26.00] | 1 [1, 1] |" in table


def test_weights_same_reuses_the_test_layer_for_every_call():
    base = ["--ts-src", "/ts", "--out", "o.json", "--profile", "x", "--tokens", "1"]
    assert petit_layer.parse_args(base + ["--weights", "same", "--layers", "40"]).weights == "same"
    built = []

    def build(i):
        built.append(i)
        return f"layer{i}"
    assert petit_layer.timed_layer_set("same", 40, "test-layer", build) == ["test-layer"] * 40 and built == []
    assert petit_layer.timed_layer_set("test", 1, "test-layer", build) == ["test-layer"] and built == []
    assert petit_layer.timed_layer_set("test", 3, "test-layer", build) == ["layer0", "layer1", "layer2"]
    assert petit_layer.timed_layer_set("random", 2, "test-layer", build) == ["layer0", "layer1"]
    assert built == [0, 1, 2, 0, 1]


def test_traced_exit_leaves_through_libc_exit():
    """--traced-exit: the C library's exit() (atexit handlers, a tracer's finalizer included), not os._exit."""
    base = ["--ts-src", "/ts", "--out", "o.json", "--tokens", "1", "--profile", "dsv41_flash"]
    assert not petit_layer.parse_args(base).traced_exit
    assert petit_layer.parse_args(base + ["--traced-exit"]).traced_exit
    calls = []

    class Libc:
        def exit(self, code):
            calls.append(code)

    petit_layer.traced_exit(3, Libc())
    assert calls == [3]


def test_shared_expert_fork_after_topk_holds_the_shared_gemm_back_until_the_router():
    """--shared-expert fork-after-topk: scope, router, an event after it, the quantize branch, the call, then the
    shared expert on the quantized rows in a second branch that waits for the event, join, add, as forward_normal
    with TOKENSPEED_DSV41_SHARED_AFTER_TOPK=1; an mlp without quantize_input_rows runs whole in the second branch."""
    torch = pytest.importorskip("torch")
    events = []

    class Fork:
        class _Scope:
            def __enter__(self):
                events.append("scope")
                return self

            def __exit__(self, *exc):
                events.append("join")

            def branch(self):
                class _Branch:
                    def __enter__(self):
                        events.append("branch")

                    def __exit__(self, *exc):
                        events.append("branch-end")
                return _Branch()

        def scope(self, **kw):
            assert kw == {"enable": True, "fork_in_hip_graph": True}
            return Fork._Scope()

    class Event:
        def record(self):
            events.append("record")

    class Stream:
        def wait_event(self, event):
            assert isinstance(event, Event)
            events.append("wait")

    class Method:
        def quantize_input_rows(self, layer, t):
            events.append("quantize")
            return ("rows", t)

    class Mlp:
        gate_up_proj = types.SimpleNamespace(quant_method=Method())

        def __call__(self, t, x_fp8=None):
            events.append("shared+rows" if x_fp8 is not None else "shared")
            return x_fp8[1] * 2 if x_fp8 is not None else t * 2

    routed = torch.randn(3, 8).to(torch.bfloat16)
    x = torch.randn(3, 8).to(torch.bfloat16)

    def fn():
        events.append("petit")
        return routed

    def router(t):
        events.append("router")

    fake_cuda = types.SimpleNamespace(Event=Event, current_stream=lambda: Stream())
    real_cuda = torch.cuda
    torch.cuda = fake_cuda
    try:
        out = torch.empty(3, 8, dtype=torch.bfloat16)
        call = petit_layer.with_shared_expert(fn, "fork-after-topk", Mlp(), x, out, Fork(), router)
        assert call() is routed
        assert events == ["scope", "router", "record", "branch", "quantize", "branch-end", "petit", "branch", "wait",
                          "shared+rows", "branch-end", "join"]
        assert torch.equal(out, routed + x * 2)
        events.clear()
        plain = types.SimpleNamespace()

        def whole(t):
            events.append("shared")
            return t * 2
        petit_layer.with_shared_expert(fn, "fork-after-topk", whole, x, out, Fork(), router)()
        assert events == ["scope", "router", "record", "branch", "branch-end", "petit", "branch", "wait", "shared",
                          "branch-end", "join"] and plain is not None
    finally:
        torch.cuda = real_cuda
    with pytest.raises(ValueError):
        petit_layer.with_shared_expert(fn, "fork-after-topk", Mlp(), x, out, Fork())  # needs the router stand-in
    base = ["--ts-src", "/ts", "--out", "o.json", "--tokens", "1", "--profile", "dsv41_flash"]
    assert petit_layer.parse_args(base + ["--shared-expert", "fork-after-topk"]).shared_expert == "fork-after-topk"
    assert petit_layer.shared_label({"shared_expert": "fork-after-topk", "router_standin": True}) == \
        "fork-after-topk"


def test_shared_expert_fork_before_router_opens_the_scope_before_the_router():
    """--shared-expert fork-before-router: scope, router (on the calling stream), branch, call, join, add, eager and
    captured alike, as forward_normal with TOKENSPEED_DSV41_SHARED_JOIN_MAIN=1; --router-standin in the other modes
    runs the router before the scope (the model's top-k before its fork); the sums are fork's."""
    torch = pytest.importorskip("torch")
    events = []

    class Fork:
        class _Scope:
            def __enter__(self):
                events.append("scope")
                return self

            def __exit__(self, *exc):
                events.append("join")

            def branch(self):
                class _Branch:
                    def __enter__(self):
                        events.append("branch")

                    def __exit__(self, *exc):
                        events.append("branch-end")
                return _Branch()

        def scope(self, **kw):
            assert kw == {"enable": True, "fork_in_hip_graph": True}
            return Fork._Scope()

    routed = torch.randn(3, 8).to(torch.bfloat16)
    x = torch.randn(3, 8).to(torch.bfloat16)

    def fn():
        events.append("petit")
        return routed

    def mlp(t):
        events.append("shared")
        return t * 2

    def router(t):
        events.append("router")

    out = torch.empty(3, 8, dtype=torch.bfloat16)
    assert petit_layer.with_shared_expert(fn, "fork-before-router", mlp, x, out, Fork(), router)() is routed
    assert events == ["scope", "router", "branch", "shared", "branch-end", "petit", "join"]
    assert torch.equal(out, routed + x * 2)
    events.clear()
    out2 = torch.empty(3, 8, dtype=torch.bfloat16)
    petit_layer.with_shared_expert(fn, "fork", mlp, x, out2, Fork(), router)()
    assert events == ["router", "scope", "branch", "shared", "branch-end", "petit", "join"] and torch.equal(out2, out)
    events.clear()
    # a rank with no rows: the router (the model's top-k runs on 0 rows too), then the call alone
    assert petit_layer.with_shared_expert(fn, "fork-before-router", mlp, x[:0], out[:0], Fork(), router)() is routed
    assert events == ["router", "petit"]
    with pytest.raises(ValueError):
        petit_layer.with_shared_expert(fn, "fork-before-router", mlp, x, out, Fork())  # needs the router stand-in
    base = ["--ts-src", "/ts", "--out", "o.json", "--tokens", "1", "--profile", "dsv41_flash"]
    assert petit_layer.parse_args(base + ["--shared-expert", "fork-before-router"]).shared_expert == "fork-before-router"
    assert petit_layer.parse_args(base + ["--shared-expert", "fork", "--router-standin"]).router_standin
    with pytest.raises(SystemExit):
        petit_layer.parse_args(base + ["--router-standin"])  # only beside a shared-expert chain
    assert petit_layer.shared_label({"shared_expert": "fork", "router_standin": True}) == "fork+router"
    assert petit_layer.shared_label({"shared_expert": "fork-before-router", "router_standin": True}) == \
        "fork-before-router"
    assert petit_layer.shared_label({"shared_expert": "fork"}) == "fork"
    assert petit_layer.shared_label({}) == "none"
    assert petit_layer.ROUTER_STANDIN == (384, 6)


def test_router_standin_is_a_gate_gemm_and_a_top6():
    torch = pytest.importorskip("torch")
    route = petit_layer.router_standin(16, "cpu", seed=0)
    values, ids = route(torch.randn(3, 16).to(torch.bfloat16))
    assert ids.shape == (3, 6) and int(ids.max()) < 384 and values.dtype == torch.bfloat16


def test_output_digest_is_the_bytes_in_order():
    torch = pytest.importorskip("torch")
    a = torch.arange(6, dtype=torch.bfloat16).reshape(2, 3)
    b = torch.ones(2, 3, dtype=torch.bfloat16)
    import hashlib
    want = hashlib.sha256(a.view(torch.uint8).numpy().tobytes() + b.view(torch.uint8).numpy().tobytes()).hexdigest()
    assert petit_layer.output_digest([a, b]) == want
    assert petit_layer.output_digest([b, a]) != want
    c = a.clone()
    c[0, 0] = torch.tensor(1e-3, dtype=torch.bfloat16)  # one element's bits
    assert petit_layer.output_digest([c, b]) != want
    assert petit_layer.output_digest([a.t().contiguous().t(), b]) == want  # layout aside, the values in order


def test_rows_carry_the_shared_output_digest():
    rep = {"max_over_ranks_median_ms": 1.0, "max_over_ranks_min_ms": 1.0, "max_over_ranks_max_ms": 1.0,
           "per_rank_median_ms": [1.0, 1.0]}

    def record(digests):
        per_rank = [{"shared_expert_check": {"out_sha256": d}} if d else {} for d in digests]
        return {"args": {"shared_expert": "fork"}, "profile": {"name": "p"}, "world_size": 2, "petit_switches": {},
                "tokenspeed": {"test": {"sha256": "s"}},
                "results": [{"tokens_per_gpu": 451, "pass": True, "per_rank": per_rank,
                             "timing_ms": {"graph": {"per_repetition": [rep]}}}]}

    import hashlib
    row = petit_layer.record_rows(record(["aa", "bb"]))[0]
    assert row["shared_out_sha256"] == hashlib.sha256(b"aa bb").hexdigest()
    assert petit_layer.record_rows(record(["bb", "aa"]))[0]["shared_out_sha256"] != row["shared_out_sha256"]
    assert petit_layer.record_rows(record(["aa", None]))[0]["shared_out_sha256"] == ""
    assert "shared_out_sha256" in petit_layer.ROW_FIELDS


def test_rows_carry_the_timed_output_digest():
    """TIMED_OUT_RULE: the --rows column timed_out_sha256 is the SHA-256 of the ranks' timed_out_sha256 in rank
    order, the same value the result records; '' for a JSON from before the digest or a rank without one."""
    rep = {"max_over_ranks_median_ms": 1.0, "max_over_ranks_min_ms": 1.0, "max_over_ranks_max_ms": 1.0,
           "per_rank_median_ms": [1.0, 1.0]}

    def record(digests):
        per_rank = [{"timed_out_sha256": d} if d else {} for d in digests]
        return {"args": {}, "profile": {"name": "p"}, "world_size": 2, "petit_switches": {},
                "tokenspeed": {"test": {"sha256": "s"}},
                "results": [{"tokens_per_gpu": 466, "pass": True, "per_rank": per_rank,
                             "timed_out_sha256": petit_layer.ranks_digest(digests),
                             "timing_ms": {"graph": {"per_repetition": [rep, rep]},
                                           "eager": {"per_repetition": [rep]}}}]}

    import hashlib
    rows = petit_layer.record_rows(record(["aa", "bb"]))
    want = hashlib.sha256(b"aa bb").hexdigest()
    assert [r["timed_out_sha256"] for r in rows] == [want] * 3  # every mode and repetition of the token count
    assert record(["aa", "bb"])["results"][0]["timed_out_sha256"] == want
    assert petit_layer.record_rows(record(["bb", "aa"]))[0]["timed_out_sha256"] != want
    assert petit_layer.record_rows(record(["aa", None]))[0]["timed_out_sha256"] == ""
    old = record(["aa", "bb"])
    old["results"][0]["per_rank"] = [{}, {}]
    assert petit_layer.record_rows(old)[0]["timed_out_sha256"] == ""
    assert petit_layer.ROW_FIELDS[-1] == "timed_out_sha256" and rows[0]["shared_out_sha256"] == ""
    assert "bit for bit" in petit_layer.TIMED_OUT_RULE


def test_timed_output_digest_tells_two_trees_outputs_apart():
    """TIMED_OUT_RULE end to end on CPU tensors: per rank output_digest of the timed layers' outputs, then
    ranks_digest; equal for bit-equal outputs (another layout of the same values included), different for one
    element's bits on one rank, for the layers' order, and a rank with no rows (0 x hidden) still digests."""
    torch = pytest.importorskip("torch")
    gen = torch.Generator().manual_seed(0)
    ranks = [[torch.randn(3, 8, generator=gen).to(torch.bfloat16) for _ in range(2)] for _ in range(2)]
    ranks.append([torch.empty(0, 8, dtype=torch.bfloat16)] * 2)

    def run(outs):
        return petit_layer.ranks_digest([petit_layer.output_digest(o) for o in outs])

    base = run(ranks)
    assert base == run([[t.clone() for t in o] for o in ranks])
    assert base == run([[t.t().contiguous().t() for t in o] for o in ranks])
    flipped = [[t.clone() for t in o] for o in ranks]
    flipped[1][1][2, 7] = torch.tensor(1.0, dtype=torch.bfloat16) + flipped[1][1][2, 7]
    assert run(flipped) != base
    assert run([list(reversed(o)) for o in ranks]) != base
    assert petit_layer.output_digest(ranks[2]) == hashlib_sha256_empty()


def hashlib_sha256_empty() -> str:
    import hashlib
    return hashlib.sha256(b"").hexdigest()


def test_preshuffle_shared_expert_follows_the_model_switch(monkeypatch) -> None:
    """SHARED_PRESHUFFLE_RULE with stand-ins for TokenSpeed's switch and the model's hook: preshuffle_shared_expert
    makes post_load_weights' own call (every_projection=mode == "all", none at "none"), so the shared expert is
    preshuffled only under TOKENSPEED_DSV41_MXFP8_PRESHUFFLE=1 ("all"); a tree without the hook leaves it row-major."""
    import types
    calls = []
    model = types.ModuleType("tokenspeed.runtime.models.deepseek_v41")
    model._preshuffle_mxfp8_weights = lambda mlp, every_projection: calls.append((mlp, every_projection))
    gemm = types.ModuleType("tokenspeed_kernel.ops.gemm")
    mode = {"value": "wo_a"}
    gemm.dsv41_mxfp8_preshuffle_mode = lambda: mode["value"]
    monkeypatch.setitem(sys.modules, "tokenspeed.runtime.models.deepseek_v41", model)
    monkeypatch.setitem(sys.modules, "tokenspeed_kernel.ops.gemm", gemm)
    assert not petit_layer.preshuffle_shared_expert("mlp") and calls == [("mlp", False)]
    mode["value"] = "none"
    assert not petit_layer.preshuffle_shared_expert("mlp") and calls == [("mlp", False)]
    mode["value"] = "all"
    assert petit_layer.preshuffle_shared_expert("mlp") and calls == [("mlp", False), ("mlp", True)]
    monkeypatch.setitem(sys.modules, "tokenspeed.runtime.models.deepseek_v41",
                        types.ModuleType("tokenspeed.runtime.models.deepseek_v41"))
    assert not petit_layer.preshuffle_shared_expert("mlp") and len(calls) == 2


def test_shared_expert_preshuffle_mode_follows_the_tree(monkeypatch) -> None:
    """SHARED_PRESHUFFLE_RULE: the mode the --shared-expert check records is the tree's
    dsv41_mxfp8_preshuffle_mode; a tree without the switch reads "none"."""
    import types
    gemm = types.ModuleType("tokenspeed_kernel.ops.gemm")
    gemm.dsv41_mxfp8_preshuffle_mode = lambda: "all"
    monkeypatch.setitem(sys.modules, "tokenspeed_kernel.ops.gemm", gemm)
    assert petit_layer.shared_expert_preshuffle_mode() == "all"
    monkeypatch.setitem(sys.modules, "tokenspeed_kernel.ops.gemm", types.ModuleType("tokenspeed_kernel.ops.gemm"))
    assert petit_layer.shared_expert_preshuffle_mode() == "none"


def test_row_dispatch_is_mains_per_row_hash(tmp_path) -> None:
    """--replica-dispatch row: main's live replica column ((row + rank) x 2654435769 mod 2^32) mod copies, one column
    for all of a row's routes (mega_moe_stage.py 194-195); replica_router needs no TokenSpeed function for it."""
    torch = pytest.importorskip("torch")
    rows = torch.arange(6)
    for rank in (0, 3):
        want = [(((r + rank) * 2654435769) % 2**32) % 3 for r in range(6)]
        assert petit_layer.row_hash_columns(rows, rank, torch.tensor(3)).tolist() == want
    # 10 slots for 8 experts over 2 ranks: expert 2 in slots 2 and 7, expert 5 in slots 4 and 5
    row = torch.tensor([0, 1, 2, 3, 5, 5, 4, 2, 6, 7])
    ids = torch.tensor([[2, 5], [5, 2], [2, 0], [5, 1], [2, 5], [1, 2]])
    for rank in (0, 1):
        slots = petit_layer.replica_router(row, 8, "row", 0, rank, 2, None)(ids)
        assert torch.equal(row[slots], ids) and slots.dtype == torch.int64
        for t in range(ids.shape[0]):
            col = (((t + rank) * 2654435769) % 2**32) % 2
            for k, e in enumerate(ids[t].tolist()):
                if e in (2, 5):
                    assert slots[t, k] == {2: (2, 7), 5: (4, 5)}[e][col]
    # the shares of the columns over T rows; None is the even limit
    shares = petit_layer.row_column_shares(4, 1, 2)
    cols = [(((t + 1) * 2654435769) % 2**32) % 2 for t in range(4)]
    assert shares.tolist() == [cols.count(0) / 4, cols.count(1) / 4]
    assert petit_layer.row_column_shares(None, 0, 4).tolist() == [0.25] * 4


def test_replica_balance_row_dispatch_splits_by_the_rows_hashed_columns(tmp_path, capsys) -> None:
    """--replica-balance --replica-dispatch row: without --row-tokens each replica takes 1/copies (as hash); with T
    rows a step a source's routes of an expert follow the shares of the columns its rows hash to, the replicas in
    slot order."""
    torch = pytest.importorskip("torch")
    row = torch.tensor([0, 1, 2, 3, 5, 5, 4, 2, 6, 7])
    torch.save({"physical_to_logical_map": torch.stack([row, row])}, tmp_path / "r.pt")
    for rank, routes_of_2 in ((0, 100), (1, 20)):
        count = torch.ones((2, 8), dtype=torch.int64)
        count[:, 2] = routes_of_2
        torch.save({"logical_count": count, "ep_rank": rank}, tmp_path / f"r-DP{rank}.expert-load.pt")
    sources = [torch.load(tmp_path / f"r-DP{r}.expert-load.pt")["logical_count"][1] for r in (0, 1)]
    hashed = petit_layer.replica_rank_loads(sources, row, 8, "hash", 1, 2, None)
    by_row = petit_layer.replica_rank_loads(sources, row, 8, "row", 1, 2, None)
    assert by_row[0] == pytest.approx(hashed[0]) and by_row[1] == pytest.approx(hashed[1])
    routes, _ = petit_layer.replica_rank_loads(sources, row, 8, "row", 1, 2, None, row_tokens=1)
    # one row a step: source r's routes of expert 2 all go to column ((0 + r) x K mod 2^32) mod 2
    c0, c1 = ((0 * 2654435769) % 2**32) % 2, ((1 * 2654435769) % 2**32) % 2
    want0 = 6 + 100 * (c0 == 0) + 20 * (c1 == 0) + (c0 == 0) + (c1 == 0)
    assert routes[0] == pytest.approx(want0) and sum(routes) == pytest.approx(6 + 6 + 120 + 2)
    out = tmp_path / "b.json"
    assert petit_layer.main(["--replica-balance", "--counts", str(tmp_path), "--placement", str(tmp_path / "r.pt"),
                             "--layers", "1", "--replica-dispatch", "row", "--replica-dispatch", "hash",
                             "--json-out", str(out)]) == 0
    got = json.loads(out.read_text())
    assert got["layers"][0]["row"]["busiest_over_mean"] == pytest.approx(got["layers"][0]["hash"]["busiest_over_mean"])
    assert got["row_tokens"] is None and "row: mean busiest/mean" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        petit_layer.main(["--replica-balance", "--counts", str(tmp_path), "--placement", str(tmp_path / "r.pt"),
                          "--choice", "hash", "--row-tokens", "8"])


def test_step_draw_row_choice_takes_each_rows_hashed_column() -> None:
    """--stage-balance --replica-dispatch row: a drawn token's routes to a replicated expert take the column its row
    in its source rank hashes to; with one replicated expert of every route, the slot rows follow the columns."""
    torch = pytest.importorskip("torch")
    phys2log = [0, 1, 0, 1]  # experts 0 and 1, each on both ranks (2 slots a rank)
    weight = torch.tensor([1.0, 1.0])
    gen = torch.Generator().manual_seed(0)
    routes, hot = petit_layer.step_draw_loads(weight, phys2log, 2, 3, 2, 2, gen, "row")
    # every token routes to both experts; its row t on source s takes column ((t + s) K mod 2^32) mod 2 for both
    cols = [(((t + s) * 2654435769) % 2**32) % 2 for s in range(2) for t in range(3)]
    assert routes == [2 * cols.count(0), 2 * cols.count(1)] and sum(routes) == 12
    with pytest.raises(SystemExit):
        petit_layer.stage_balance_main(["x.json", "--replica-dispatch", "random"])


def _fake_tree(root, updater=True, plan=True, accessor=True):
    """A TokenSpeed tree stand-in with the files switch_refusals reads; its expert_rebalance.py has a minimal
    plan_slot_moves (contract of main's: unchanged, same-GPU copy, else a receive from the first holding rank)."""
    moe = root / "python/tokenspeed/runtime/moe"
    moe.mkdir(parents=True)
    if updater:
        (moe / "expert_location_updater.py").write_text("class ExpertLocationUpdater:\n    pass\n")
    if plan:
        (moe / "expert_rebalance.py").write_text('''
from types import SimpleNamespace
def plan_slot_moves(old_row, new_row, *, ep_rank, ep_rank_nodes, num_local):
    old, new = [int(v) for v in old_row], [int(v) for v in new_row]
    first, recv, send, local, free = ep_rank * num_local, [], [], [], []
    for d in range(num_local):
        e = new[first + d]
        if old[first + d] == e:
            continue
        held = [s for s in range(num_local) if old[first + s] == e]
        if held:
            local.append((d, held[0]))
        else:
            recv.append((d, next(p for p, x in enumerate(old) if x == e) // num_local))
    for p, e in enumerate(new):
        r = p // num_local
        if r != ep_rank and old[p] != e and e not in old[r * num_local:(r + 1) * num_local]:
            src = next(q for q, x in enumerate(old) if x == e)
            if src // num_local == ep_rank:
                send.append((src - first, r))
    return SimpleNamespace(recv=recv, send=send, local_copy=local, free_rider=free)
''')
    gluon = root / "tokenspeed-kernel/python/tokenspeed_kernel/ops/moe"
    gluon.mkdir(parents=True)
    (gluon / "gluon.py").write_text("def gluon_petit_slot_tensors(layer):\n    return ()\n" if accessor else "x = 1\n")
    return root


def test_switch_plan_diffs_two_placements_and_counts_the_moves_bytes(tmp_path, capsys) -> None:
    """--switch-plan: per layer and rank the changed slots, and with --ts-src the tree's plan_slot_moves (loaded by
    path) as receives, sends, same-GPU copies and their bytes."""
    torch = pytest.importorskip("torch")
    a = torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3]])
    b = torch.tensor([[0, 1, 2, 3], [2, 1, 0, 3]])  # layer 1: experts 0 and 2 swap ranks
    torch.save({"physical_to_logical_map": a}, tmp_path / "a.pt")
    torch.save({"physical_to_logical_map": b}, tmp_path / "b.pt")
    assert petit_layer.plan_switch_diff(a[1], b[1], 2) == {"slots_per_rank": 2, "changed_by_rank": [1, 1],
                                                           "changed": 2}
    with pytest.raises(ValueError):
        petit_layer.plan_switch_diff(a[1], b[1], 3)
    moves = types.SimpleNamespace(recv=[(0, 1)], send=[(0, 1)], local_copy=[(1, 0)], free_rider=[(1, 0)])
    assert petit_layer.moves_bytes(moves, 10) == {"recv": 1, "send": 1, "local_copy": 1, "free_rider": 1,
                                                  "changed": 3, "bytes_received": 10, "bytes_sent": 10,
                                                  "bytes_local_written": 40}
    tree = _fake_tree(tmp_path / "ts")
    out = tmp_path / "s.json"
    assert petit_layer.main(["--switch-plan", str(tmp_path / "a.pt"), str(tmp_path / "b.pt"), "--ranks", "2",
                             "--ts-src", str(tree), "--slot-bytes", "100", "--json-out", str(out)]) == 0
    got = json.loads(out.read_text())
    assert [r["changed"] for r in got["layers"]] == [0, 2]
    assert got["layers"][1]["moves_by_rank"][0]["recv"] == 1 and got["layers"][1]["moves_by_rank"][0]["send"] == 1
    assert got["summary"]["bytes_received_by_rank"] == [100, 100] and got["summary"]["max_bytes_received"] == 100
    assert "2 slots change over 2 layers; the busiest rank receives 0.000 GB" in capsys.readouterr().out
    assert petit_layer.main(["--switch-plan", str(tmp_path / "a.pt"), str(tmp_path / "b.pt"), "--ranks", "2"]) == 0


def test_switch_to_refuses_a_tree_without_the_mover_or_the_slot_accessor(tmp_path) -> None:
    """--switch-to: the arguments it needs, and a TokenSpeed tree lacking main's updater, its move plan or the Petit
    slot accessor (Part 1's code, --slot-accessor) is refused at argument parsing, before any GPU work."""
    full = _fake_tree(tmp_path / "full")
    assert petit_layer.switch_refusals(full) == []
    no_acc = _fake_tree(tmp_path / "noacc", accessor=False)
    assert any("slot accessor tokenspeed_kernel.ops.moe.gluon:gluon_petit_slot_tensors" in m
               for m in petit_layer.switch_refusals(no_acc))
    assert len(petit_layer.switch_refusals(full, "tokenspeed_kernel.ops.moe.gluon:petit_slots")) == 1
    bare = _fake_tree(tmp_path / "bare", updater=False, plan=False)
    missing = petit_layer.switch_refusals(bare)
    assert any("ExpertLocationUpdater" in m for m in missing) and any("plan_slot_moves" in m for m in missing)
    assert petit_layer.switch_refusals(full, "nocolon") == ["--slot-accessor 'nocolon': expected MODULE:FUNCTION"]
    base = ["--out", "o.json", "--profile", "dsv41_flash", "--tokens", "256", "--routing", "counts", "--counts",
            str(tmp_path), "--count-layer", "3", "--placement", "a.pt", "--switch-to", "b.pt"]
    a = petit_layer.parse_args(["--ts-src", str(full), *base, "--replica-dispatch", "row", "--mode", "graph"])
    assert a.switch_to == "b.pt" and a.slot_accessor == petit_layer.SLOT_ACCESSOR
    for bad in (["--ts-src", str(no_acc), *base, "--replica-dispatch", "row", "--mode", "graph"],
                ["--ts-src", str(full), *base, "--mode", "graph"],
                ["--ts-src", str(full), *base, "--replica-dispatch", "row"],
                ["--ts-src", str(full), *base, "--replica-dispatch", "row", "--mode", "graph", "--stages"]):
        with pytest.raises(SystemExit):
            petit_layer.parse_args(bad)


def sample_inputs():
    mix = {}
    for i in range(4, 9):
        full = [32768] * i + [16000] * (8 - i)
        if i == 7:
            full[3], full[7] = full[7], full[3]
        if i == 8:
            full[7] = 30000
        mix[f"mix{i}"] = ["00:00:00.000000", full, list(range(8, 16)), [60] * 8]
    return dict(COMMON_MIX=mix, COMMON_PLANS=dict(placed="a" * 64, replanned="b" * 64),
                COMMON_COUNTS="c" * 64, DECODE=[[n] + [60] * 7 for n in range(71, 85)],
                INPUTS=dict(checkpoint="test/model@" + "1" * 40, index="2" * 64, config="3" * 64,
                            placement="4" * 64, counts="5" * 64))


@pytest.fixture
def experiment_inputs(tmp_path, monkeypatch):
    if "PETIT_EXPERIMENT_INPUTS" not in os.environ:
        path = tmp_path / "inputs.json"
        path.write_text(json.dumps(sample_inputs()))
        monkeypatch.setenv("PETIT_EXPERIMENT_INPUTS", str(path))
    return json.loads(Path(os.environ["PETIT_EXPERIMENT_INPUTS"]).read_text())


def test_experiment_inputs_required_only_for_experiments(monkeypatch, tmp_path, capsys):
    import petit_joint as j
    monkeypatch.delenv("PETIT_EXPERIMENT_INPUTS", raising=False)
    for path in (None, tmp_path / "absent", tmp_path / "bad"):
        if path:
            monkeypatch.setenv("PETIT_EXPERIMENT_INPUTS", str(path))
            if path.name == "bad":
                path.write_text("not JSON")
        args = petit_layer.parse_args(["--ts-src", "/ts", "--out", "o", "--profile", "x", "--tokens", "1"])
        assert args.mode == "both" and args.reps == 3
        with pytest.raises(SystemExit, match="PETIT_EXPERIMENT_INPUTS"):
            petit_layer.main(["--read-common", "missing.json"])
        with pytest.raises(SystemExit):
            common_args(monkeypatch)
        assert "PETIT_EXPERIMENT_INPUTS" in capsys.readouterr().err
        for call in (lambda: next(petit_layer.common_vectors()), lambda: j.FIXED, lambda: j.RESIDUAL_SETTINGS,
                     lambda: petit_layer.main(["--joint-export", "missing.json"])):
            with pytest.raises(ValueError, match="PETIT_EXPERIMENT_INPUTS"):
                call()
        for flag in ("--joint", "--residual"):
            with pytest.raises(ValueError, match="PETIT_EXPERIMENT_INPUTS"):
                petit_layer.main(["--read-" + flag[2:], "missing.json"])
            with pytest.raises(ValueError, match="PETIT_EXPERIMENT_INPUTS"):
                petit_layer.main([flag, "decode", "--phase", "check", "--ts-src", "/ts", "--tokens", "32768",
                                  "--count-layer", "9", "--counts", "missing.json", "--placement", "plan.pt",
                                  "--checkpoint", "model", "--out", "o"])


def test_experiment_input_layout(monkeypatch, tmp_path):
    import petit_joint as j
    path = tmp_path / "inputs.json"
    monkeypatch.setenv("PETIT_EXPERIMENT_INPUTS", str(path))
    path.write_text('{"DECODE": [], "DECODE": []}')
    with pytest.raises(ValueError, match="duplicate"):
        j.experiment_inputs()
    for change in (
        lambda d: d.pop("COMMON_PLANS"),
        lambda d: d.update(stops=[]),
        lambda d: d["COMMON_MIX"].update(mix4=[]),
        lambda d: d["COMMON_MIX"]["mix4"][2].pop(),
        lambda d: d["COMMON_MIX"]["mix5"][1].__setitem__(1, 32769),
        lambda d: d["COMMON_MIX"]["mix7"][1].reverse(),
        lambda d: d["COMMON_MIX"]["mix8"].__setitem__(0, "missing"),
        lambda d: d.update(COMMON_MIX=dict(reversed(d["COMMON_MIX"].items()))),
        lambda d: d.update(COMMON_PLANS=dict(reversed(d["COMMON_PLANS"].items()))),
        lambda d: d["COMMON_PLANS"].update(placed="x" * 64),
        lambda d: d.update(COMMON_COUNTS="1" * 63),
        lambda d: d["DECODE"].pop(),
        lambda d: d["DECODE"].reverse(),
        lambda d: d["DECODE"][0].__setitem__(1, True),
        lambda d: d["DECODE"][0].__setitem__(1, 60.0),
        lambda d: d["INPUTS"].update(checkpoint="test/model@main"),
        lambda d: d["INPUTS"].update(counts=None),
        lambda d: d["INPUTS"].pop("index"),
    ):
        data = sample_inputs()
        change(data)
        path.write_text(json.dumps(data))
        with pytest.raises(ValueError, match="EXPERIMENT"):
            j.experiment_inputs()


def test_experiment_input_replay(experiment_inputs):
    import petit_joint as j
    assert j.FIXED["inputs"] == j.RESIDUAL_SETTINGS["inputs"] == j.INPUTS == experiment_inputs["INPUTS"]
    assert petit_layer.COMMON_PLANS == experiment_inputs["COMMON_PLANS"]
    assert petit_layer.COMMON_COUNTS == experiment_inputs["COMMON_COUNTS"]
    assert j.DECODE == tuple(map(tuple, experiment_inputs["DECODE"]))
    assert petit_layer.COMMON_MIX == {k: tuple(v) for k, v in experiment_inputs["COMMON_MIX"].items()}


def test_experiment_reader_binds_supplied_digests(experiment_inputs, monkeypatch, tmp_path):
    import petit_joint as j
    common = common_record(monkeypatch, "check")
    joint = joint_records(monkeypatch)[0]
    # Keep the digests well formed while changing the expected identities.
    experiment_inputs["COMMON_PLANS"]["placed"] = "0" * 64
    experiment_inputs["INPUTS"]["placement"] = "0" * 64
    path = tmp_path / "changed.json"
    path.write_text(json.dumps(experiment_inputs))
    monkeypatch.setenv("PETIT_EXPERIMENT_INPUTS", str(path))
    with pytest.raises(ValueError, match="inputs"):
        petit_layer.check_common_header(common, "check", None)
    with pytest.raises(ValueError, match="header"):
        j.header(joint, "check", None)


def common_args(monkeypatch, *extra):
    for key in petit_layer.petit_switches():
        monkeypatch.delenv(key)
    monkeypatch.setenv(petit_layer.SHARE_INPUT, "0")
    return ready_args("eager", "32768", "--common-prompt", "--unmarked-only", "--iters", "3", *extra)


def test_common_prompt_modes(experiment_inputs, monkeypatch):
    for flags, phase in (([], "timed"), (["--check-only"], "check"), (["--diagnostic"], "diagnostic")):
        args = common_args(monkeypatch, *flags)
        assert petit_layer.common_settings(vars(args), petit_layer.petit_switches()) == phase
        for switches in ({}, {petit_layer.SHARE_INPUT: "1"},
                         {petit_layer.SHARE_INPUT: "0", petit_layer.FUSED_PROMPT: "0"},
                         {petit_layer.SHARE_INPUT: "0", petit_layer.READY_TILES: "0"}):
            with pytest.raises(ValueError, match="only TOKENSPEED"):
                petit_layer.common_settings(vars(args), switches)
    for bad in (["--check-only", "--diagnostic"], ["--check-only", "--common-check", "c.json"],
                ["--mode", "graph"], ["--count-layer", "8"],
                ["--weights", "test"], ["--tokens", "26934"], ["--seed", "1"], ["--replica-dispatch", "row"]):
        with pytest.raises(SystemExit):
            common_args(monkeypatch, *bad)
    with pytest.raises(SystemExit):
        ready_args("eager", "32768", "--diagnostic")


def test_common_prompt_shapes_and_roles(experiment_inputs):
    vectors = {k: (rows, counts) for k, rows, counts in petit_layer.common_vectors()}
    assert len(vectors) == 24
    for eligible in range(4, 9):
        rows, counts = vectors[f"mix{eligible}"]
        assert rows == counts and len(set(rows)) > 1
        assert sum(x >= 26934 for x in rows) == eligible
    for name in ("mix4", "mix8"):
        rows, counts = vectors[name + "-short"]
        _, full, new, running = experiment_inputs["COMMON_MIX"][name]
        assert rows == [128 * p + 6 * d for p, d in zip(new, running)]
        assert max(rows) < 4096 and counts == vectors[name][0] == full
        for n in rows:
            launch = petit_layer.expected_common_launch("common", n, counts)
            assert launch["capable"] and not launch["i8"] and not launch["fused"]
    for rank in range(8):
        low, high = (vectors[f"edge{e}-r{rank}"][0] for e in (26933, 26934))
        assert [b - a for a, b in zip(low, high)] == [int(i == rank) for i in range(8)]
        assert min(low) == 26933 and min(high) == 26934
        for arm, nlo, nhi in (("off", 0, 0), ("local", 7, 8), ("common", 0, 8)):
            for v, expected in ((low, nlo), (high, nhi)):
                assert sum(petit_layer.expected_common_launch(arm, n, v)["fused"] for n in v) == expected
    assert list(petit_layer.common_schedule("check", 3, 0)) == []
    order = list(petit_layer.common_schedule("timed", 3, 0))
    assert [order[i][2] for i in (0, 6, 12)] == ["off", "local", "common"]
    assert [order[i][1] for i in (0, 3, 6, 9)] == ["add", "consumer", "consumer", "add"]


def test_common_prompt_closure(experiment_inputs, petit_cpu, monkeypatch):
    import torch
    tree = Path(os.environ["TS_SRC"])
    source = petit_layer.extract_closures((tree / petit_layer.TEST_REL).read_text())
    adapted = petit_layer.common_closures(source)
    assert petit_layer.common_closures(adapted) == adapted
    with pytest.raises(ValueError, match="maximum"):
        petit_layer.common_closures("def run(): pass")
    mod, _ = petit_layer.load_test(tree, common_prompt=True)
    monkeypatch.setattr(mod, "kernel_moe_apply", lambda *args, **kw: kw)
    _, rows, counts = next(case for case in petit_layer.common_vectors() if case[0] == "mix8-short")
    x = torch.zeros((rows[0], 2))
    _, run = mod._closures(x, None, None, None, 0, 8, "cpu", len(x), counts, None, None)
    kwargs = run()
    _, full, new, running = experiment_inputs["COMMON_MIX"]["mix8"]
    assert kwargs["min_num_tokens_per_gpu"] == min(full)
    assert kwargs["max_num_tokens_per_gpu"] == max(full)
    assert kwargs["num_tokens_global"] == sum(counts)
    assert len(x) == 128 * new[0] + 6 * running[0]


def test_common_prompt_real_launches(experiment_inputs, petit_cpu, monkeypatch):
    import runpy
    from dataclasses import replace
    mod, _, config = petit_cpu
    source = Path(os.environ["TS_KERNEL_TEST"]) / "amd/ops/moe/test_gluon_petit_variants.py"
    recorder = runpy.run_path(str(source))
    mm = mod._petit_launch_module()
    recorder["_record_grid_launches"](mm, monkeypatch, live_rows="pair", include_early=False)
    monkeypatch.setattr(mm, "kFusedPromptForced", None)
    monkeypatch.setattr(mm, "kCommonPrompt", False, raising=False)
    for arm in ("off", "local"):
        petit_layer.select_common_arm(mm, arm)
        for name, rows, counts in petit_layer.common_vectors():
            if name.startswith("edge") and not name.endswith("r0"):
                continue
            for rank, n in enumerate(rows):
                adapter = mm._MegaMoESolution(config._solution_id_for_tokens(n))
                params = recorder["_launch_params"](mm, adapter.Config, n, reduce_routes=True, round_rows=max(counts))
                params = replace(params, logical_inter_dim=2304, rank=rank)
                with petit_layer.observe_common_launch(mm, petit_layer.expected_common_launch(arm, n, counts)):
                    assert adapter.Invoke(params, False) == 0
    # Local code cannot silently stand in for the common arm in a mixed batch.
    wrong = petit_layer.expected_common_launch("common", 32768, [26933, 32768])
    with pytest.raises(ValueError, match="wrong launch"), petit_layer.observe_common_launch(mm, wrong):
        full = mm._MegaMoESolution(config._solution_id_for_tokens(32768))
        params = recorder["_launch_params"](mm, full.Config, 32768, reduce_routes=True, round_rows=32768)
        assert full.Invoke(replace(params, logical_inter_dim=2304), False) == 0
    with pytest.raises(ValueError, match="one Petit request"), petit_layer.observe_common_launch(mm, wrong):
        pass
    petit_layer.select_common_arm(mm, "common")
    assert mm.kCommonPrompt and mm.kFusedPromptForced is None
    monkeypatch.delattr(mm, "kCommonPrompt")
    with pytest.raises(ValueError, match="integrated"):
        petit_layer.select_common_arm(mm, "local")


def test_common_prompt_byte_check():
    import torch
    expected = torch.tensor([0., 1.], dtype=torch.bfloat16)
    for bad in (torch.tensor([-0., 1.], dtype=torch.bfloat16), expected.float(), expected[:1]):
        with pytest.raises(ValueError, match="byte mismatch"):
            petit_layer.common_equal([bad], [expected], "output")
    original = torch.arange(12, dtype=torch.uint8).reshape(2, 6)[:, :4]
    petit_layer.common_equal([original], [original.clone()], "wire")
    damaged = original.clone()
    damaged[-1, -1] ^= 1
    with pytest.raises(ValueError, match="wire"):
        petit_layer.common_equal([damaged], [original], "wire")


def common_record(monkeypatch, phase):
    extra = {"check": ["--check-only"], "diagnostic": ["--diagnostic"], "timed": []}
    args = vars(common_args(monkeypatch, *extra[phase]))
    if phase != "check":
        args["common_check"] = "check.json"
    source = dict(commit="a" * 40, dirty_paths=0)
    record = dict(experiment="common_prompt", phase=phase, all_pass=True, args=args, toolkit=source,
                  tokenspeed=source.copy(), plans=petit_layer.COMMON_PLANS, counts_sha256=petit_layer.COMMON_COUNTS,
                  test=dict(path=petit_layer.TEST_REL, sha256="a" * 64, closures_sha256="b" * 64),
                  runtime=dict(devices=["gfx950"] * 8, torch="test", hip="test"),
                  petit_switches=petit_layer.petit_switches(), results=[])
    for plan in record["plans"]:
        for name, rows, counts in petit_layer.common_vectors():
            checks, blocks = [], []
            for rank, n in enumerate(rows):
                arms = {}
                for arm in petit_layer.COMMON_ARMS:
                    launch = petit_layer.expected_common_launch(arm, n, counts)
                    arms[arm] = dict(eager=launch, capture=copy.deepcopy(launch), eager_exact=True,
                                     progress=True, replay_exact=True)
                sends = [0] * 416
                sends[52 * (7 if name == "idle" and rank == 0 else rank)] = n * 6
                digests = dict.fromkeys(("input", "logical", "wire", "routed", "add", "consumer"), "b" * 64)
                checks.append(dict(rank=rank, sha256=digests, sends=sends, arms=arms, reference=True, one_stream=True))
            for rep, endpoint, arm in petit_layer.common_schedule(phase, args["reps"], len(record["results"])):
                samples = []
                for rank, n in enumerate(rows):
                    if phase == "diagnostic":
                        launch = checks[rank]["arms"][arm]["eager"]
                        marks = ["begin", "router"] + (["gate_up", "down"] if n else [])
                        marks += [k + s for k in launch["kernels"] for s in (".start", ".end")]
                        marks += ["routed", "join", "add", "consumer"]
                        samples.append(dict(anchor_before_ns=1, anchor_after_ns=2, finished_ns=50000000,
                                            device_ms={k: j for j, k in enumerate(marks)}, launch=launch))
                    else:
                        samples.append([1.0, 2.0, 3.0] if rank else [5.0, 1.0, 1.0])
                blocks.append(dict(rep=rep, endpoint=endpoint, arm=arm, exact=True, per_rank=samples,
                                   start_utc_ns=1, end_utc_ns=2))
            record["results"].append(dict(plan=plan, case=name, rows=rows, counts=counts, per_rank=checks,
                                          load=petit_layer.common_load(checks, rows), blocks=blocks))
    return record


def test_common_prompt_reader(experiment_inputs, monkeypatch, tmp_path, capsys):
    paths = write_records(tmp_path, (common_record(monkeypatch, phase) for phase in ("check", "timed", "diagnostic")))
    assert petit_layer.main(["--read-common", *paths]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "experiment=common_prompt exact_io=True phases=3 cases=48"
    assert json.loads(lines[49])["max_over_ranks_median_ms"] == 3.0
    assert json.loads(lines[-1])["verdict"] == "overlap"
    with pytest.raises(SystemExit):
        petit_layer.main(["--read-common", paths[1]])
    with pytest.raises(SystemExit):
        petit_layer.main(["--read-common", paths[0], paths[2]])


def test_common_prompt_reader_rejects_drift(experiment_inputs, monkeypatch):
    check = common_record(monkeypatch, "check")
    timed = common_record(monkeypatch, "timed")
    row = timed["results"][0]
    timed["args"]["warmup"] += 1
    with pytest.raises(ValueError, match="settings or revision drift"):
        petit_layer.check_common_header(timed, "timed", check)
    timed["args"]["warmup"] -= 1
    rank = row["per_rank"][0]
    arm = rank["arms"]["local"]
    for target, key, bad in [
            (timed, "all_pass", False), (timed, "results", timed["results"][:-1]), (timed["toolkit"], "dirty_paths", 1),
            (row, "case", "mix5"), (row["load"], "routes", [0] * 8), (rank, "rank", 7), (rank, "reference", False),
            (rank, "one_stream", False), (arm, "progress", False), (arm, "replay_exact", False),
            (arm["eager"], "fused", False), (arm["capture"], "capable", False),
            (arm["eager"], "kernels", ["Stage1", "Stage2", "Combine"]), (arm["eager"], "compute_inter", 0),
            (row["blocks"][0], "arm", "local"), (row["blocks"][0], "exact", False),
            (row["blocks"][0], "per_rank", [[1., 1., 1.]] * 7), (row["blocks"][0]["per_rank"], 0, [1., 2., float("nan")]),
            (rank["sha256"], "wire", ""), (rank, "sends", [0] * 416)]:
        original = target[key]
        target[key] = bad
        with pytest.raises(ValueError):
            petit_layer.check_common_record(timed, "timed")
        target[key] = original
    for key in rank["sha256"]:
        original = rank["sha256"][key]
        rank["sha256"][key] = "c" * 64
        with pytest.raises(ValueError, match="drift"):
            petit_layer.check_common_record(timed, "timed", check)
        rank["sha256"][key] = original
    marked = common_record(monkeypatch, "diagnostic")
    diag = marked["results"][0]["blocks"][0]["per_rank"][0]
    del diag["device_ms"]["gate_up"]
    with pytest.raises(ValueError, match="diagnostic"):
        petit_layer.check_common_record(marked, "diagnostic", check)


def test_common_prompt_input_refusals(experiment_inputs, monkeypatch, tmp_path):
    import torch
    args = common_args(monkeypatch)
    path = tmp_path / "wrong.expert-load.pt"
    torch.save(dict(logical_count=torch.ones(40, 384, dtype=torch.int64)), path)
    args.counts = [str(path)] * 8
    with pytest.raises(ValueError, match="layer 9 counts"):
        petit_layer.common_inputs(args)
    plans = dict(placed=torch.arange(416), replanned=torch.arange(416).roll(1))
    assert petit_layer.common_excluded("mix4", plans) is None
    assert petit_layer.common_excluded("idle", plans).tolist() == list(range(52)) + [415]
    rows = [1] * 7 + [0]
    sends = [dict(sends=[6 * n] + [0] * 415) for n in rows]
    with pytest.raises(ValueError, match="empty destination"):
        petit_layer.common_load(sends, rows)


def test_common_prompt_diagnostic_fork():
    import torch
    from contextlib import nullcontext
    marks = []
    x = torch.ones((3, 2), dtype=torch.bfloat16)
    out = torch.empty_like(x)
    fork = types.SimpleNamespace(scope=lambda **kw: nullcontext(fork), branch=nullcontext)
    call = petit_layer.with_shared_expert(lambda: 2 * x, "fork", lambda t: t, x, out, fork, lambda t: t, marks.append)
    assert torch.equal(call(), 2 * x)
    assert torch.equal(out, 3 * x)
    assert marks == ["router", "down", "routed", "join"]


def test_joint_matrix(experiment_inputs):
    import petit_joint as j
    decode = list(j.cases(petit_layer, "decode"))
    assert [v["rows"][0] for v in decode] == [*range(426, 505, 6), 468]
    assert [v["live"] for v in decode[:-1]] == [[6 * n for n in row] for row in experiment_inputs["DECODE"]]
    assert decode[-1]["live"] == decode[7]["live"]
    assert all(v["layers"] == list(range(40)) and v["counts"] == [max(v["live"])] * 8
               and min(v["live"]) < max(v["live"]) and v["rows"] == v["counts"] for v in decode)
    prompt = list(j.cases(petit_layer, "prompt"))
    assert len(prompt) == 58 and prompt[5]["layers"] == [9] and prompt[6]["layers"] == [29]
    assert [v["moved"] for v in prompt] == [False] * 29 + [True] * 29
    for edge in (26933, 26934):
        assert {v["rows"].index(edge) for v in prompt if v["case"].startswith(f"edge{edge}")} == set(range(8))
    assert j.ARMS == {"decode": ("off", "routed", "shared", "joint"),
                      "prompt": ("unchanged", "prologue", "shared", "joint")}
    for kind in j.ARMS:
        order = list(j.schedule(kind, "timed", 0))
        reps = 4 if kind == "decode" else 3
        assert len(order) == reps * 8 and [entry[2] for entry in order[::8]] == list(j.ARMS[kind])[:reps]
        assert [entry[1] for entry in order[::8]] == (["post", "next"] * 2)[:reps]


def test_nonzero_case_rotation():
    import petit_joint as j
    assert list(petit_layer.common_schedule("diagnostic", 1, 5)) == [
        (0, "diagnostic", arm) for arm in ("common", "off", "local")]
    assert list(j.schedule("decode", "timed", 3))[:8] == [
        (0, end, arm) for end in ("next", "post") for arm in ("joint", "off", "routed", "shared")]
    assert list(j.schedule("prompt", "diagnostic", 1, residual=True)) == [
        (0, "diagnostic", "reader"), (0, "diagnostic", "off"), (1, "diagnostic", "off"),
        (1, "diagnostic", "reader"), (2, "diagnostic", "reader"), (2, "diagnostic", "off")]


def test_joint_reader_selection_limits():
    import petit_joint as j
    for kind, sizes in (("decode", [(426, False), (432, True), (433, False), (498, True), (504, False)]),
                        ("prompt", [(26933, False), (26934, True), (32768, True), (32769, False)])):
        for n, eligible in sizes:
            case = dict(rows=[n] * 8, counts=[n] * 8, layers=[9])
            assert (j.expected(kind, "joint", n, n)["mode"] == "joint") is eligible
            assert j.residual_launch(kind, "reader", case, 0)["readers"] == ([9] if eligible else [])
            if kind == "prompt":
                assert petit_layer.expected_common_launch("local", n, case["counts"])["fused"] is eligible
                case["counts"][7] += 1
                assert j.residual_launch(kind, "reader", case, 0)["readers"] == []


def test_joint_real_launches(experiment_inputs, petit_cpu, monkeypatch):
    import runpy
    import petit_joint as j
    from tokenspeed_kernel.ops.moe import joint_decode, joint_prompt
    mod, _, config = petit_cpu
    source = Path(os.environ["TS_KERNEL_TEST"]) / "amd/ops/moe/test_gluon_petit_variants.py"
    invoke = runpy.run_path(str(source))["_invoke_launches"]
    mm = mod._petit_launch_module()
    for kind, arms in j.ARMS.items():
        for case in j.cases(petit_layer, kind):
            if case["moved"]:
                continue
            rows, counts = case["rows"], case["counts"]
            low = min(counts) if rows == counts else None
            for rank, n in enumerate(rows):
                for arm in arms:
                    scope = (joint_decode.force(arm, n) if kind == "decode" else
                             joint_prompt.force(arm, n, common=False))
                    with scope, monkeypatch.context() as mp:
                        launches = invoke(mm, mp, config, n, max(counts), rank, min_round_rows=low)
                    for _, grid, _, kw, _, kernel in launches:
                        assert len(grid) == 1 and kw["num_warps"] == kernel.kNumWarps
                    actual = [([name.removeprefix("MegaMoE"), grid[0]], kernel)
                              for name, grid, *_, kernel in launches]
                    wanted = j.expected(kind, arm, n, max(counts))
                    j.verify_route(mm, actual, wanted, n)
                    if wanted["route"] in ("JointPrompt", "JointDecode"):
                        with pytest.raises(ValueError, match="schedule"):
                            j.verify_route(mm, actual, j.expected(kind, arms[0], n, max(counts)), n)
                    if arm == "joint":
                        with pytest.raises(ValueError, match="grid"):
                            j.verify_route(mm, [(["Stage12", 1], actual[0][1]), *actual[1:]], wanted, n)


def test_joint_eager_padding(petit_cpu, monkeypatch):
    import torch
    import petit_joint as j
    from tokenspeed_kernel.ops.moe._triton import row_mask
    from tokenspeed_kernel.ops.tuning import is_warming_up

    mod, _, config = petit_cpu
    run = types.SimpleNamespace(kind="decode", mod=mod, live=372, n=426)
    pair = torch.tensor([372, 426], dtype=torch.int32)
    out = torch.full((426, 2), -0., dtype=torch.bfloat16)
    calls = []

    def clear(rows, n, sizes):
        calls.append(is_warming_up())
        assert sizes is pair and n == 426
        rows[n * sizes[0] // sizes[1]:].zero_()

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(mod.petit, "gluon_petit_live_requests", lambda device: pair)
    monkeypatch.setattr(row_mask, "zero_padded_rows", clear)
    ordinary = j.expected("decode", "joint", 426, 426)
    assert not config.decode_combine(426, round_rows=426)
    original = mod.petit._zero_filler_rows
    original(out, 426)
    assert not calls and out[372, :1].view(torch.uint8).tolist() == [0, 128]
    with j.eager_padding(run, ordinary):
        assert not is_warming_up()
        mod.petit._zero_filler_rows(out, 426)
        assert not is_warming_up()
    assert calls == [True] and mod.petit._zero_filler_rows is original
    assert out[371, :1].view(torch.uint8).tolist() == [0, 128]
    assert not torch.count_nonzero(out[372:].view(torch.uint8))
    with pytest.raises(ValueError, match="ordinary padded eager clear"):
        with j.eager_padding(run, ordinary):
            pass
    for run.n, run.live, arm, capture in ((426, 426, "off", False), (468, 372, "routed", False),
                                        (468, 372, "joint", False), (426, 372, "off", True)):
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capture)
        with j.eager_padding(run, j.expected("decode", arm, run.n, run.n)):
            assert mod.petit._zero_filler_rows is original


def test_joint_decode_rows(monkeypatch):
    from contextlib import nullcontext
    import torch
    import petit_joint as j
    run = types.SimpleNamespace(kind="decode", rank=0, arm="joint", mode="off", route="ordinary",
                                live=372, n=426, pl=petit_layer)
    slots = torch.arange(426 * 6).view(426, 6).int() % 416
    row = torch.arange(416) % 384
    layer = types.SimpleNamespace(i=9, placement=types.SimpleNamespace(physical_to_logical_map=row[None]),
                                  route=types.SimpleNamespace(slots=slots.clone(), ids=row[slots].int()))
    run.layers = [layer]
    routed = torch.zeros((426, 2), dtype=torch.bfloat16)
    routed[:372] = 1
    j.check_rows(run, layer, slots, routed)
    for name, tensor, pos, bad in (
        ("physical slots", slots, (0, 3), -1),
        ("physical slots", slots, (372, 2), 416),
        ("logical ids", layer.route.ids, (371, 0), 383),
        ("logical ids", layer.route.ids, (425, 5), 382),
        ("routed filler bytes", routed.view(torch.uint8), (372, 1), 128),
    ):
        old = tensor[pos].item()
        tensor[pos] = bad
        with pytest.raises(ValueError) as exc:
            j.check_rows(run, layer, slots, routed)
        actual, expected = (old, bad) if name == "logical ids" else (bad, old)
        assert str(exc.value) == (f"EXPERIMENT {name} rank=0 layer=9 requested=joint selected=off "
                                  f"route=ordinary live=372 rows=426 index={pos} actual={actual} expected={expected}")
        tensor[pos] = old
    wire = torch.zeros((2, 6, 4), dtype=torch.uint8)
    changed = wire.clone()
    changed[1, 5, 2] = 128
    with pytest.raises(ValueError, match="wire 0 bytes rank=0 layer=9 .*actual=128 expected=0"):
        j.check_bytes(run, [changed], [wire], "wire", layer)
    run.inputs = (None, None)
    monkeypatch.setattr(j, "observe", lambda *_: nullcontext({"routed": routed}))
    monkeypatch.setattr(j, "step", lambda *_: (routed + 1, routed + 2, routed + 3))
    for end, size in (("post", 3), ("next", 4)):
        outputs = j.chain(run, end, launch={})
        assert len(outputs) == size and outputs[0] is routed
        want = [t.clone() for t in outputs]
        routed[372, 0] = -0.
        with pytest.raises(ValueError, match="replay routed bytes rank=0 layer=9 .*actual=128 expected=0"):
            j.check_bytes(run, outputs, want, "replay")
        routed[372, 0] = 0.


def test_joint_snapshot_signed_zero(monkeypatch):
    import torch
    import petit_joint as j

    ns = types.SimpleNamespace
    zeros = torch.zeros((1, 2), dtype=torch.bfloat16)
    route = ns(sends=torch.zeros(416), ids=zeros, weights=zeros)
    layer = ns(i=9, route=route, moe=ns(experts=ns(slot_ids=zeros)))
    run = ns(n=1, live=1, rank=0, arm="off", mode="off", route="ordinary",
             mod=ns(_joint_received=lambda *_: ()), progress=ns(wire=zeros[:, None], raw=None, layout=None, slot=0))
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda _: None)
    monkeypatch.setattr(j, "check_rows", lambda *_: None)
    monkeypatch.setattr(j, "ordered_sum", lambda *_: zeros)
    for name, routed, added in (("ordered sum", -zeros, zeros), ("BF16 add", zeros, -zeros)):
        args = (run, layer, dict(routed=routed, down=zeros), zeros, zeros, added, zeros, zeros)
        run.residual = False
        j.details(*args)
        run.residual = True
        with pytest.raises(ValueError, match=f"{name} bytes rank=0 .*actual=128 expected=0"):
            j.details(*args)


def test_joint_decode_checkpoint_routes(experiment_inputs, petit_cpu):
    import torch
    import petit_joint as j
    if "PETIT_JOINT_COUNTS" not in os.environ:
        pytest.skip("optional pinned joint counts and placement")
    data = j.counts(petit_layer, [os.environ["PETIT_JOINT_COUNTS"]])
    rt = petit_cpu[0]._rebalance_runtime()
    case = next(j.cases(petit_layer, "decode"))
    for i in case["layers"]:
        row, _ = petit_layer.placement_row(os.environ["PETIT_JOINT_PLAN"], i, 416)
        for rank, live in enumerate(case["live"]):
            n = case["rows"][rank]
            run = types.SimpleNamespace(rank=rank, live=live, n=n, arm="off", mode="off", route="ordinary")
            p = rt.ExpertLocationMetadata.from_physical_to_logical_map(
                row[None], 384, ep_size=8, ep_rank=rank, ep_rank_nodes=(0,) * 8)
            p.enable_load_recording(rt.Mapping(rank=rank, world_size=8, moe_ep_size=8),
                                    local_rows=True, windowed=False)
            p.reserve_load_rows(n)
            dispatch = rt.EplbDispatch(p.logical_to_all_physical_map[0], p.logical_to_all_physical_map_num_valid[0],
                                       p.physical_load[0], p.load_rows.recording_enabled, rank)
            moe = types.SimpleNamespace(eplb_route_hash=rt.v4.petit_eplb_route_hash(dispatch, p.load_rows, layer_index=i),
                                        experts=lambda **kw: kw["topk_output"].topk_ids)
            layer = types.SimpleNamespace(i=i, row=row, placement=p, moe=moe)
            layer.route = j.draw(petit_layer, rt, data, layer, rank, n, live, "decode", "cpu")
            with p.load_rows.local_replay(n, live):
                slots = rt.v4.DeepseekV4MoE._forward_routed_experts(
                    moe, None, moe._compute_topk_output(), 8 * n, n, True, min_num_tokens_per_gpu=n,
                    low_latency=None, x_quantized=None, routing_staged=False)
            j.check_rows(run, layer, slots, torch.zeros((n, 1), dtype=torch.bfloat16))
            assert torch.equal(p.physical_load[0], layer.route.sends)
            assert p.physical_load.sum() == live * 6


def test_joint_return_order(petit_cpu):
    import torch
    import petit_joint as j
    mod, _, _ = petit_cpu
    route = torch.tensor([2**24, 1., -(2**24), 3., .25, .25]).bfloat16()
    rows = route.view(1, 6, 1).expand(2, 6, 5120).contiguous()
    assert (j.ordered_sum(mod, rows.view(torch.uint8), False) == 3.5).all()
    codec = mod._route_output_module()
    wire = torch.cat(codec.RouteI8QuantizeReference(rows), -1)
    assert torch.equal(j.ordered_sum(mod, wire, True), codec.RouteI8CombineReference(rows))
    t = torch.ones(1)
    run = types.SimpleNamespace(inputs=(t,), layers=[], frozen=[t.clone()], pl=petit_layer)
    j.check_inputs(run)
    t.zero_()
    with pytest.raises(ValueError, match="input drift"):
        j.check_inputs(run)


def joint_records(monkeypatch, *, residual=False):
    import petit_joint as j
    import hashlib
    import struct
    case = next(c for c in j.cases(petit_layer, "prompt") if c["case"] == "mix7")
    monkeypatch.setattr(j, "cases", lambda pl, kind, **kw: iter([case]))
    checks = []
    for rank, n in enumerate(case["rows"]):
        sends = [n] * 6 + [0] * 410
        hashes = dict.fromkeys(j.RESIDUAL_FIELDS if residual else j.FIELDS, "2" * 64)
        hashes["sends"] = hashlib.sha256(struct.pack("<416i", *sends)).hexdigest()
        arms = {}
        for arm in (j.PAIR if residual else j.ARMS["prompt"]):
            spec = j.residual_launch("prompt", arm, case, rank) if residual else j.expected("prompt", arm, n, 32768)
            arms[arm] = dict(eager=spec, capture=copy.deepcopy(spec), exact=True, replay=True, progress=True)
        checks.append(dict(rank=rank, sha256=hashes, sends=[sends], arms=arms))
    records = []
    # Fixed first-case orders keep the reader fixture independent of the scheduler.
    orders = (("off reader", "reader off", "off reader") if residual else
              ("unchanged prologue shared joint", "prologue shared joint unchanged", "shared joint unchanged prologue"))
    first = "boundary" if residual else "post"
    for phase, ends in (("check", ()), ("timed", (first, "next")), ("diagnostic", ("diagnostic",))):
        blocks = []
        for rep, end, arm in ((i, e, a) for i, order in enumerate(orders)
                              for e in (ends[::-1] if i == 1 else ends) for a in order.split()):
            per_rank = []
            for rank, row in enumerate(checks):
                if phase == "diagnostic":
                    route = row["arms"][arm]["eager"]["launches"]
                    points = ["begin", "experts", "routed", "join", "terms" if residual else "add", "post", "next"]
                    points += [name + s for name, _ in route if name.startswith(("Stage", "Combine"))
                               for s in (".start", ".end")]
                    points += ["gate.start", "gate.end", "down.start", "down.end", "shared"]
                    per_rank.append(dict(before_ns=1, after_ns=2, finished_ns=3, device_ms={f"9:{k}": 1. for k in points}))
                else:
                    # The last rank changes on each sample. No individual median is 8.
                    per_rank.append([8. if rank == j % 8 else 1. for j in range(50)])
            blocks.append(dict(rep=rep, end=end, arm=arm, exact=True, progress=True,
                               start_utc_ns=1, end_utc_ns=2, per_rank=per_rank))
        commit = dict(commit="1" * 40, dirty_paths=0)
        records.append(dict(experiment=j.RESIDUAL if residual else "EXPERIMENT joint", kind="prompt", phase=phase,
                            settings=copy.deepcopy(j.RESIDUAL_SETTINGS if residual else j.FIXED),
                            toolkit=commit, tokenspeed=commit, runtime=dict(torch="torch", hip="hip",
                            devices=["gfx950"] * 8), test="3" * 64,
                            results=[dict(**case, checks=copy.deepcopy(checks), blocks=blocks)]))
    return records


def test_joint_reader(experiment_inputs, monkeypatch, tmp_path, capsys):
    import petit_joint as j
    records = joint_records(monkeypatch)
    files = write_records(tmp_path, records)
    assert petit_layer.main(["--read-joint", *files]) == 0
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(rows) == 1 + 8 + 12
    assert rows[1]["repetition_ms"] == [8.] * 3
    assert all(r["experiment"] == "EXPERIMENT joint" for r in rows)
    for paths in ([], files[1:], files[::-1], [*files, files[-1]]):
        with pytest.raises(ValueError):
            j.read(petit_layer, paths)


def test_joint_reader_resolution(experiment_inputs, monkeypatch, tmp_path, capsys):
    check, timed, _ = joint_records(monkeypatch)
    for block in timed["results"][0]["blocks"]:
        if block["arm"] == "joint":
            ms = 4.0 if block["end"] == "post" else [4., 5., 7.][block["rep"]]
            block["per_rank"] = [[ms] * 50 for _ in range(8)]
    assert petit_layer.main(["--read-joint", *write_records(tmp_path, [check, timed])]) == 0
    results = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    post, nxt = [r for r in results if r.get("arm") == "joint"]
    assert post["vs_control"] == dict(ratio=0.5, lo=0.5, hi=0.5, verdict="lower")
    assert post["twice_relative_sd"] == 0 and post["resolved"] is True
    assert nxt["vs_control"] == dict(ratio=5 / 8, lo=4 / 8, hi=7 / 8, verdict="lower")
    assert nxt["twice_relative_sd"] == pytest.approx(21**0.5 / 8)
    assert nxt["resolved"] is False


def test_joint_reader_refuses(experiment_inputs, monkeypatch):
    import petit_joint as j
    check, timed, diagnostic = joint_records(monkeypatch)
    for change in (
        lambda r: r["checks"][0]["arms"]["shared"]["capture"].update(shared="aux"),
        lambda r: r["checks"][3]["arms"]["joint"]["eager"].update(route="JointPrompt"),
        lambda r: r["checks"][1]["arms"]["prologue"].update(progress=False),
        lambda r: r["checks"][1]["arms"]["joint"].update(exact=False),
        lambda r: r["checks"][1]["arms"].pop("joint"),
        lambda r: r["checks"][1]["sha256"].pop("intermediate"),
        lambda r: r["checks"][2]["sha256"].update(input="4" * 64),
        lambda r: r["checks"][1]["sha256"].update(post="5" * 64),
        lambda r: r["checks"][1]["sends"][0].reverse(),
        lambda r: r["checks"].pop(),
        lambda r: r["blocks"][0].update(progress=False),
        lambda r: r["blocks"][0]["per_rank"][0].pop(),
        lambda r: r["blocks"][0]["per_rank"][0].__setitem__(1, float("nan")),
        lambda r: r["blocks"].reverse(),
        lambda r: r["blocks"].pop(),
        lambda r: r["live"].reverse(),
    ):
        wrong = copy.deepcopy(timed)
        change(wrong["results"][0])
        with pytest.raises((ValueError, KeyError)):
            j.validate(petit_layer, wrong, "timed", check)
    diagnostic["results"][0]["blocks"][0]["per_rank"][1]["device_ms"].pop("9:next")
    with pytest.raises((ValueError, KeyError)):
        j.validate(petit_layer, diagnostic, "diagnostic", check)
    for key in ("settings", "toolkit", "runtime", "test"):
        wrong = copy.deepcopy(check)
        wrong[key] = {}
        with pytest.raises((ValueError, KeyError, TypeError)):
            j.validate(petit_layer, wrong, "check")


def test_joint_cli(experiment_inputs, monkeypatch):
    import petit_joint as j
    args = ["--ts-src", "/ts", "--tokens", "32768", "--count-layer", "9", "--counts", "counts.json",
            "--placement", "plan.pt", "--joint", "decode", "--checkpoint", "model", "--out", "o"]
    for kind in j.ARMS:
        args[args.index("--joint") + 1] = kind
        assert j.parse([*args, "--phase", "check"]).joint == kind
        for phase in ("timed", "diagnostic"):
            with pytest.raises(SystemExit):
                j.parse([*args, "--phase", phase])
            assert j.parse([*args, "--phase", phase, "--joint-check", "pre"]).joint_check == "pre"
        for bad in (["--joint-check", "pre"], ["--common-prompt"], ["--stages"], ["--count-layer", "0"]):
            with pytest.raises(SystemExit):
                j.parse([*args, "--phase", "check", *bad])
    monkeypatch.setenv("TOKENSPEED_PETIT_FUSED_PROMPT", "1")
    with pytest.raises(ValueError, match="switches"):
        petit_layer.main([*args, "--phase", "check"])


def test_joint_placed_routes(experiment_inputs, petit_cpu):
    import torch
    import petit_joint as j
    mod, _, _ = petit_cpu
    rt = mod._rebalance_runtime()
    row = (torch.arange(416) % 384).long()
    data = torch.ones((8, 2, 40, 384), dtype=torch.int64)
    case = next(v for v in j.cases(petit_layer, "prompt") if v["case"] == "idle")
    exclude = petit_layer.common_excluded("idle", dict(a=row, b=j.shifted(row)))
    for placement in (row, j.shifted(row)):
        draws = []
        for rank, n in enumerate(case["rows"]):
            layer = types.SimpleNamespace(i=9, row=placement, moe=types.SimpleNamespace())
            route = j.draw(petit_layer, rt, data, layer, rank, n, n, "prompt", "cpu", exclude)
            assert torch.equal(placement[route.slots.long()], layer.moe._compute_topk_output().topk_ids)
            draws.append(dict(sends=route.sends.tolist()))
        petit_layer.common_load(draws, case["rows"])
    assert torch.equal(j.shifted(j.shifted(row)), row)
    for i in range(40):
        layer = types.SimpleNamespace(i=i, row=row, moe=types.SimpleNamespace())
        for v in j.cases(petit_layer, "decode"):
            n, live = v["rows"][0], v["live"][0]
            route = j.draw(petit_layer, rt, data, layer, 0, n, live, "decode", "cpu")
            assert route.sends.sum().item() == live * 6
            assert torch.equal(route.ids, row[route.slots.long()])


def test_joint_checkpoint(experiment_inputs, petit_cpu):
    import torch
    import petit_joint as j
    if "PETIT_JOINT_CHECKPOINT" not in os.environ:
        pytest.skip("optional pinned Flash checkpoint and placement")
    ck = j.Checkpoint(petit_layer, os.environ["PETIT_JOINT_CHECKPOINT"], os.environ["PETIT_JOINT_PLAN"])
    row, experts = petit_layer.placement_row(ck.plan, 9, 416)
    assert experts == 384
    expert = row[0].item()
    layer = types.SimpleNamespace(**{
        name: torch.empty((1, *shape), dtype=torch.uint8)
        for name, shape in (("w13_weight", (4608, 2560)), ("w13_weight_scale", (4608, 160)),
                            ("w2_weight", (5120, 1152)), ("w2_weight_scale", (5120, 72)))})
    with torch.no_grad(), ck.tensors() as get:
        j.load_expert(get, 9, expert, layer, 0)
        mlp, = petit_layer.build_shared_experts(1, 5120, "cpu", 0, load=lambda _, m: j.load_shared(get, 9, m))
        for name, dst, scale, proj, sl in (
            ("w1", layer.w13_weight, layer.w13_weight_scale, mlp.gate_up_proj, slice(0, 2304)),
            ("w3", layer.w13_weight, layer.w13_weight_scale, mlp.gate_up_proj, slice(2304, 4608)),
            ("w2", layer.w2_weight, layer.w2_weight_scale, mlp.down_proj, slice(None)),
        ):
            base = f"layers.9.ffn.experts.{expert}.{name}"
            assert torch.equal(dst[0, sl], get(base + ".weight").view(torch.uint8))
            assert torch.equal(scale[0, sl], get(base + ".scale").view(torch.uint8))
            base = f"layers.9.ffn.shared_experts.{name}"
            assert torch.equal(proj.weight[sl].view(torch.uint8), get(base + ".weight").view(torch.uint8))
            want = get(base + ".scale").view(torch.uint8).repeat_interleave(32, dim=0)
            assert torch.equal(proj.weight_scale_inv[sl], want)
        for i in range(40):
            assert all(f"layers.{i}.hc_ffn_{k}" in ck.files for k in ("fn", "base", "scale"))
            assert ("norm.weight" if i == 39 else f"layers.{i + 1}.attn_norm.weight") in ck.files
            assert all(f"layers.{i}.ffn.experts.{e}.w2.weight" in ck.files for e in range(experts))


@pytest.mark.parametrize("kind,calls", [("decode", 1), ("prompt", 4)])
@pytest.mark.parametrize("arm,end", [("joint", "next"), ("reader", "boundary"), ("reader", "next")])
def test_joint_interval(petit_cpu, monkeypatch, kind, calls, arm, end):
    import contextlib
    import torch.distributed as dist
    import petit_joint as j

    events = []

    def invoke():
        events.append("launch")
        return ["out"]

    def check(run, launch, outputs, repeats, want):
        assert outputs == want == ["out"] * calls
        events.append(repeats)

    def timer(fn, iters, barrier):
        assert barrier == dist.barrier
        events.append("start")
        for _ in range(iters):
            fn()
        events.append("end")
        return [float(calls)] * iters

    monkeypatch.setattr(j, "arm_scope", lambda *_: contextlib.nullcontext("launch"))
    monkeypatch.setattr(j, "check_call", check)
    monkeypatch.setattr(j, "chain", lambda run, end: invoke())
    monkeypatch.setattr(petit_layer.dist_timing, "time_calls", timer)
    monkeypatch.setattr(petit_layer, "common_gather", lambda sample: [sample] * 8)
    run = types.SimpleNamespace(kind=kind, want={end: ["out"]}, pl=petit_layer)
    graphs = {(arm, end): (types.SimpleNamespace(replay=invoke), ["out"])}
    block = j.measure(run, graphs, arm, end)
    assert events == ["launch"] * (10 * calls) + [10 * calls, "start"] + ["launch"] * (50 * calls) + ["end", 50 * calls]
    assert block["per_rank"] == [[1.] * 50] * 8


def test_residual_matrix_and_boundaries(experiment_inputs):
    import petit_joint as j

    decode = list(j.cases(petit_layer, "decode", residual=True))
    assert len(decode) == 28
    for i, case in enumerate(decode):
        n = 426 + i % 14 * 6
        assert case["moved"] == (i >= 14) and max(case["live"]) == n
        assert case["rows"] == case["counts"] == [n] * 8
        assert case["layers"] == list(range(40))
        for rank in range(8):
            off, on = [j.residual_launch("decode", arm, case, rank) for arm in ("off", "reader")]
            assert off["readers"] == [] and off["posts"] == on["posts"]
            stops = [0, 13, 19, 20, 39]
            assert [i for i, name in enumerate(on["posts"]) if name == "post"] == stops
            assert on["posts"].count("mega") == 35 and on["qkv"] == list(range(39))
            assert on["readers"] == ([] if n in (426, 504) else [i for i in range(40) if i not in stops])
            for launch in (off, on):
                assert launch["route"] == "ordinary" and launch["shared"] == "aux"
                assert launch["launches"] == [["Stage12", 256], ["Combine", 128]]
    prompt = list(j.cases(petit_layer, "prompt", residual=True))
    assert len(prompt) == 58
    for case in prompt:
        for rank, n in enumerate(case["rows"]):
            off, on = [j.residual_launch("prompt", arm, case, rank) for arm in ("off", "reader")]
            assert off["readers"] == [] and off["route"] == on["route"]
            assert on["readers"] == ([9] if n >= 26934 and not case["case"].endswith("-short") else [])
            assert on["shared"] == ("aux" if n else "idle")
            assert off["posts"] == on["posts"]
            if not n:
                assert on["posts"] == ["idle"] and not on["qkv"]
            elif n >= 4096:
                assert on["posts"] == ["shifted"]
            elif 1536 < n < 4096:
                assert on["posts"] == ["post"]
    assert list(j.schedule("decode", "timed", 0, residual=True))[:8] == [
        (0, "boundary", "off"), (0, "boundary", "reader"), (0, "next", "off"), (0, "next", "reader"),
        (1, "next", "reader"), (1, "next", "off"), (1, "boundary", "reader"), (1, "boundary", "off")]
    assert not list(j.schedule("prompt", "check", 0, residual=True))


def test_residual_cli_and_reader(experiment_inputs, monkeypatch, tmp_path, capsys):
    import petit_joint as j

    for kind in ("prompt", "decode"):
        cmd = ["--ts-src", "/ts", "--tokens", "32768", "--count-layer", "9", "--counts", "counts.json",
               "--placement", "plan.pt", "--residual", kind, "--checkpoint", "model", "--out", "o"]
        assert j.parse([*cmd, "--phase", "check"]).residual == kind
        for phase in ("timed", "diagnostic"):
            assert j.parse([*cmd, "--phase", phase, "--residual-check", "c"]).residual_check == "c"
            for bad in ([], ["--joint-check", "c"], ["--joint", kind, "--joint-check", "c"]):
                with pytest.raises(SystemExit):
                    j.parse([*cmd, "--phase", phase, *bad])
    records = joint_records(monkeypatch, residual=True)
    files = write_records(tmp_path, records)
    assert petit_layer.main(["--read-residual", *files]) == 0
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert rows[0]["experiment"] == "EXPERIMENT residual"
    assert {(r["end"], r["arm"]) for r in rows if "repetition_ms" in r} == {
        (end, arm) for end in ("next", "boundary") for arm in ("off", "reader")}
    assert all(r["repetition_ms"] == [8.] * 3 and not r["resolved"] for r in rows if "repetition_ms" in r)
    with pytest.raises(ValueError, match="wrong experiment"):
        petit_layer.main(["--read-joint", files[0]])
    check, timed, diag = records
    for change in (
        lambda r: r["checks"][0]["arms"]["reader"]["capture"].update(posts=["post"]),
        lambda r: r["checks"][0]["arms"]["reader"]["eager"].update(readers=[]),
        lambda r: r["checks"][0]["arms"]["reader"]["capture"].update(qkv=[]),
        lambda r: r["checks"][0]["sha256"].pop("quantized"),
        lambda r: r["checks"][0]["sha256"].pop("qkv"),
        lambda r: r["checks"][0]["arms"]["reader"].update(progress=False),
    ):
        wrong = copy.deepcopy(check)
        change(wrong["results"][0])
        with pytest.raises(ValueError):
            j.validate(petit_layer, wrong, "check")
    timed["results"][0]["blocks"][0]["arm"] = "joint"
    with pytest.raises(ValueError, match="order"):
        j.validate(petit_layer, timed, "timed", check)
    diag["results"][0]["blocks"][0]["per_rank"][0]["device_ms"].pop("9:terms")
    with pytest.raises(KeyError):
        j.validate(petit_layer, diag, "diagnostic", check)


def test_residual_checkpoint_next_projection(experiment_inputs, petit_cpu):
    import torch
    import petit_joint as j
    from tokenspeed.runtime.models import deepseek_v41 as model

    if "PETIT_JOINT_CHECKPOINT" not in os.environ:
        pytest.skip("optional pinned checkpoint")
    ck = j.Checkpoint(petit_layer, os.environ["PETIT_JOINT_CHECKPOINT"], os.environ["PETIT_JOINT_PLAN"])
    config = types.SimpleNamespace(**ck.config)
    start = model._ced_decoder_start(config)
    assert sorted([i - 1 for i in config.engram_layer_ids] +
                  [start - 1, start, config.num_hidden_layers - 1]) == list(j.STOPS)
    with torch.no_grad(), ck.tensors() as get:
        attn = j.load_attention(petit_layer, model, get, 10, "cpu")
        linear = attn.wq_a_wkv
        for name, sl in (("wq_a", slice(0, 1280)), ("wkv", slice(1280, 1792))):
            prefix = f"layers.10.attn.{name}"
            assert torch.equal(linear.weight[sl].view(torch.uint8), get(prefix + ".weight").view(torch.uint8))
            scales = get(prefix + ".scale").view(torch.uint8).repeat_interleave(32, dim=0)
            assert torch.equal(linear.weight_scale_inv[sl], scales)
        assert model._quantize_attention_input(linear.quant_method, torch.empty(0, dtype=torch.bfloat16), None)
        for i in range(1, 40):
            for name in ("hc_attn_fn", "hc_attn_base", "hc_attn_scale", "attn.wq_a.weight", "attn.wkv.scale"):
                assert f"layers.{i}.{name}" in ck.files


def test_residual_exact_endpoints():
    import torch
    import petit_joint as j
    tensors = dict(post=[torch.zeros(1, dtype=torch.bfloat16)], next=[torch.ones(1, dtype=torch.bfloat16)],
                   mixes=[torch.zeros(1)] * 3, quantized=[torch.zeros(1, dtype=torch.float8_e4m3fn),
                                                         torch.ones(1, dtype=torch.uint8)],
                   qkv=[torch.ones(1, dtype=torch.bfloat16)])
    want = j.residual_outputs({9: tensors}, decode=False)
    assert len(want["boundary"]) == 7 and len(want["next"]) == 8
    for i in range(8):
        got = [t.clone() for t in want["next"]]
        got[i].view(torch.uint8)[0] ^= 1
        with pytest.raises(ValueError, match="byte mismatch"):
            petit_layer.common_equal(got, want["next"], "chain")


def test_residual_projection_consumes_join(petit_cpu, monkeypatch):
    import contextlib
    import torch
    import petit_joint as j
    from tokenspeed.runtime.models import deepseek_v41 as model

    mod, _, _ = petit_cpu
    rows = torch.ones(2, 5120, dtype=torch.bfloat16)
    shared = rows.clone()
    quant = model.MXFP8Rows(rows.to(torch.float8_e4m3fn), torch.ones(2, 160, dtype=torch.uint8), "rowwise")
    residual = rows[:, None].repeat(1, 4, 1)
    attn = model.DeepseekV41Attention.__new__(model.DeepseekV41Attention)
    torch.nn.Module.__init__(attn)
    calls = []

    class Projection(torch.nn.Module):
        def forward(self, codes, *, block_scale, output_dtype):
            calls.append((codes, block_scale))
            return rows[:, :1792].contiguous().to(output_dtype), None

    attn.wq_a_wkv = Projection()
    layer = types.SimpleNamespace(i=9, context=None, attn=attn, join=None, norm=None,
                                  decoder=types.SimpleNamespace(_forward_ffn=lambda *a, **kw: (rows, shared)))
    run = types.SimpleNamespace(n=2, mod=mod, model=model, case={"layers": [9]}, ckpt=types.SimpleNamespace(config={}))
    launch = dict(posts=["shifted"], readers=[9])
    monkeypatch.setattr(mod, "_residual_dispatch", lambda *a, **kw: contextlib.nullcontext(None))
    monkeypatch.setattr(mod, "_residual_post", lambda *a, **kw: (residual, rows, (), quant))

    def step(project):
        return j.residual_step(run, layer, residual, rows, (None,) * 3, project, None, launch, False,
                               dict(routed=rows, down=shared))

    assert step(False)[-1] == () and not calls
    assert step(True)[-1][0].shape == (2, 1792)
    assert len(calls) == 1 and calls[0][0] is quant.codes and calls[0][1] is quant.scales
    monkeypatch.setattr(attn, "_project_qkv", lambda y, q: attn.wq_a_wkv(
        q.codes.clone(), block_scale=q.scales, output_dtype=y.dtype)[0])
    with pytest.raises(ValueError, match="replaced"):
        step(True)


def _install_fake_petit(monkeypatch, kernels):
    """install_forcing over a fake Petit whose MegaMoESolutionAdapter.Kernels is ``kernels`` (no GPU, no TokenSpeed)."""
    petit = types.SimpleNamespace(_select_mega_moe_producer_geometry=lambda *a: "cta64",
                                  _MegaMoeProducerGeometry={})
    adapter = type("MegaMoESolutionAdapter", (), {"Kernels": kernels,
                                                  "Config": types.SimpleNamespace(kProducerBlocks=64)})
    mega_moe = types.ModuleType("lib.moe.rocm.mega_moe")
    mega_moe.MegaMoESolutionAdapter = adapter
    loader = types.ModuleType("tokenspeed_kernel.thirdparty.gluon_petit")
    loader.load_petit_kernel = lambda: petit
    for name, mod in {"tokenspeed_kernel": types.ModuleType("tokenspeed_kernel"),
                      "tokenspeed_kernel.thirdparty": types.ModuleType("tokenspeed_kernel.thirdparty"),
                      "tokenspeed_kernel.thirdparty.gluon_petit": loader,
                      "lib": types.ModuleType("lib"), "lib.moe": types.ModuleType("lib.moe"),
                      "lib.moe.rocm": types.ModuleType("lib.moe.rocm"), "lib.moe.rocm.mega_moe": mega_moe}.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(petit_layer.Forcing, "candidate", None)
    monkeypatch.setattr(petit_layer.Forcing, "stage2", None)
    monkeypatch.setattr(petit_layer.Forcing, "launched", set())
    monkeypatch.setattr(petit_layer.Forcing, "modes", set())
    monkeypatch.setattr(petit_layer.Forcing, "kernel_args", [])
    petit_layer.install_forcing()
    return adapter()


def test_decode_modes_record_what_kernels_received(monkeypatch) -> None:
    """DECODE_MODES_RULE: the wrapper records the truthy mode arguments Petit's Kernels received, bound by its own
    signature: positional on the branch (ed1e16ac), keywords on the rebuild branch (42a01f71), none on main."""
    calls = []

    def branch(self, external, m64, w8, reduce_routes, fuse_stage2, split_hot_experts, pipelined_dispatch,
               compute_inter):
        calls.append((fuse_stage2, split_hot_experts, pipelined_dispatch, compute_inter))
        return "kernels"

    a = _install_fake_petit(monkeypatch, branch)
    assert petit_layer.Forcing.kernel_args[:5] == ["self", "external", "m64", "w8", "reduce_routes"]
    # EP8 default (every mode on, 2,304 logical columns), then the old path (every switch 0)
    assert a.Kernels(False, True, True, True, True, True, True, 2304) == "kernels"
    a.Kernels(False, True, True, True, False, False, False, 0)
    assert calls == [(True, True, True, 2304), (False, False, False, 0)]  # passed through unchanged
    assert petit_layer.Forcing.modes == {
        ("fuse_stage2", "split_hot_experts", "pipelined_dispatch", "compute_inter=2304"), ()}
    assert petit_layer.Forcing.launched == {(64, True, True)}
    assert (petit_layer.decode_modes_label(petit_layer.Forcing.modes)
            == "none fuse_stage2+split_hot_experts+pipelined_dispatch+compute_inter=2304")

    def rebuild(self, external, m64, w8, reduce_routes, input_bf16=False, fuse_stage2=False,
                pipelined_dispatch=False, compute_inter=0, share_w2=False, weight_policy=False):
        return "old"

    a = _install_fake_petit(monkeypatch, rebuild)
    assert a.Kernels(True, False, False, True, fuse_stage2=True) == "old"  # TOKENSPEED_PETIT_FUSED_STAGE2 only
    assert petit_layer.decode_modes_label(petit_layer.Forcing.modes) == "fuse_stage2"

    a = _install_fake_petit(monkeypatch, lambda self, external, m64, w8, reduce_routes: "main")
    a.Kernels(True, False, False, True)  # main (5bee7b92): no mode arguments
    assert petit_layer.decode_modes_label(petit_layer.Forcing.modes) == "none"
    assert petit_layer.decode_modes_label([]) == ""


def test_rows_carry_the_launched_decode_modes() -> None:
    record = _record()
    record["results"][0]["decode_modes"] = "fuse_stage2+pipelined_dispatch"
    rows = petit_layer.record_rows(record, "x.json")
    assert "decode_modes" in petit_layer.ROW_FIELDS
    assert {r["decode_modes"] for r in rows} == {"fuse_stage2+pipelined_dispatch"}
    assert {r["decode_modes"] for r in petit_layer.record_rows(_record(), "y.json")} == {""}  # older JSON


def test_force_decode_mode_parses_into_the_forced_set() -> None:
    """--force-decode-mode MODE=ROWS (repeatable; compile_check.py's DECODE_MODES_FORCED_RULE) as a dict, {} when not
    given; a malformed word, an unknown mode, a negative or non-integer ROWS and a mode given twice are refused."""
    base = ["--ts-src", "/ts", "--out", "o.json", "--profile", "dsv41_flash", "--tokens", "6"]
    assert petit_layer.parse_args(base).forced_decode_modes == {}
    a = petit_layer.parse_args(base + ["--force-decode-mode", "fused_stage2=512", "--force-decode-mode",
                                       "logical_inter=0"])
    assert a.forced_decode_modes == {"fused_stage2": 512, "logical_inter": 0}
    assert a.force_decode_mode == ["fused_stage2=512", "logical_inter=0"]  # as given, in the JSON's args
    for bad in (["fused_stage2"], ["fused_stage2=-1"], ["fused_stage2=x"], ["hot_experts=4"],
                ["fused_stage2=1", "--force-decode-mode", "fused_stage2=2"]):
        with pytest.raises(SystemExit):
            petit_layer.parse_args(base + ["--force-decode-mode", *bad])


def _fake_petit_hook(monkeypatch, hook=True):
    """A stand-in Petit for force_decode_modes: lib.moe.rocm.mega_moe a package whose MegaMoESolutionAdapter is
    defined in a sibling module (as the tree's mega_moe.py), kDecodeModesForced there when ``hook``."""
    impl = types.ModuleType("lib.moe.rocm.mega_moe_impl")
    impl.__file__ = "/tree/lib/moe/rocm/mega_moe.py"
    impl.MegaMoESolutionAdapter = type("MegaMoESolutionAdapter", (), {"__module__": impl.__name__})
    if hook:
        impl.kDecodeModesForced = {}
    package = types.ModuleType("lib.moe.rocm.mega_moe")
    package.MegaMoESolutionAdapter = impl.MegaMoESolutionAdapter
    loaded = []
    loader = types.ModuleType("tokenspeed_kernel.thirdparty.gluon_petit")
    loader.load_petit_kernel = lambda: loaded.append(1)
    for name, mod in {"tokenspeed_kernel": types.ModuleType("tokenspeed_kernel"),
                      "tokenspeed_kernel.thirdparty": types.ModuleType("tokenspeed_kernel.thirdparty"),
                      "tokenspeed_kernel.thirdparty.gluon_petit": loader,
                      "lib": types.ModuleType("lib"), "lib.moe": types.ModuleType("lib.moe"),
                      "lib.moe.rocm": types.ModuleType("lib.moe.rocm"), package.__name__: package,
                      impl.__name__: impl}.items():
        monkeypatch.setitem(sys.modules, name, mod)
    return impl, loaded


def test_force_decode_modes_sets_the_hook_on_the_adapters_module(monkeypatch) -> None:
    """DECODE_MODES_FORCED_RULE: the forced set lands in kDecodeModesForced of the module that defines
    MegaMoESolutionAdapter, after Petit's loader ran; an empty set imports nothing."""
    impl, loaded = _fake_petit_hook(monkeypatch)
    petit_layer.force_decode_modes({}, "/tree")
    assert loaded == [] and impl.kDecodeModesForced == {}
    petit_layer.force_decode_modes({"fused_stage2": 512, "logical_inter": 0}, "/tree")
    assert loaded == [1] and impl.kDecodeModesForced == {"fused_stage2": 512, "logical_inter": 0}


def test_force_decode_modes_refuses_a_tree_without_the_hook(monkeypatch) -> None:
    """A tree before the hook (ed1e16ac and earlier) exits naming the tree and TOKENSPEED_PETIT_<MODE>=N."""
    _fake_petit_hook(monkeypatch, hook=False)
    with pytest.raises(SystemExit) as refused:
        petit_layer.force_decode_modes({"fused_stage2": 512}, "/trees/ed1e16ac")
    text = str(refused.value)
    assert "/trees/ed1e16ac" in text and "kDecodeModesForced" in text and "TOKENSPEED_PETIT_<MODE>=N" in text


def test_main_forces_before_the_layer_its_weights_and_the_first_call() -> None:
    """main sets the hook in every rank right after the test's import: before the layer is built, its weights are
    processed (the warm-up) and Petit is called."""
    src = inspect.getsource(petit_layer.main)
    at = src.index("force_decode_modes(a.forced_decode_modes, ts_src)")
    assert src.index("load_test(ts_src") < at
    for later in ("mod._TestMoeLayer(", "kernel_moe_process_weights(", "switch_run(", "install_forcing("):
        assert at < src.index(later), later


def test_rows_and_label_carry_the_forced_set() -> None:
    """--rows records forced_decode_modes ('MODE=ROWS;...', '' none or an older JSON) and keeps a forced run's
    petit_switches key apart from the unforced one ('force:MODE=ROWS' items)."""
    record = _record()
    record["forced_decode_modes"] = {"logical_inter": 0, "fused_stage2": 512}
    rows = petit_layer.record_rows(record, "x.json")
    assert petit_layer.ROW_FIELDS[-3:] == ("forced_decode_modes", "decode_modes", "timed_out_sha256")
    assert {r["forced_decode_modes"] for r in rows} == {"fused_stage2=512;logical_inter=0"}
    assert {r["petit_switches"] for r in rows} == {"force:fused_stage2=512;force:logical_inter=0"}
    record["petit_switches"] = {"TOKENSPEED_PETIT_FUSED_STAGE2": "0"}
    assert {r["petit_switches"] for r in petit_layer.record_rows(record, "x.json")} == {
        "FUSED_STAGE2=0;force:fused_stage2=512;force:logical_inter=0"}
    old = petit_layer.record_rows(_record(), "y.json")
    assert {(r["forced_decode_modes"], r["petit_switches"]) for r in old} == {("", "off")}
    record["forced_decode_modes"] = {}
    assert {r["forced_decode_modes"] for r in petit_layer.record_rows(record, "z.json")} == {""}
