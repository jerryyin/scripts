#!/usr/bin/env python3
"""Device-free tests of dsv41_router_outputs.py: case discovery, loading a dump, the comparisons (no TokenSpeed)."""

from __future__ import annotations

import json
import sys

import numpy as np

import dsv41_router_outputs as ro


def _dump(tmp_path, case, part, arrays, **record):
    files = {}
    for name, a in arrays.items():
        suffix = "f32" if a.dtype == np.float32 else "i32"
        a.tofile(tmp_path / f"{case}.{name}.{suffix}")
        files[name] = {"file": f"{case}.{name}.{suffix}", "shape": list(a.shape), "dtype": suffix}
    (tmp_path / f"{case}.dump.json").write_text(json.dumps({"case": case, "part": part, "files": files, **record}))


def test_cases_and_load_round_trip(tmp_path):
    ids = np.arange(12, dtype=np.int32).reshape(2, 6)
    _dump(tmp_path, "router-remap-m2", "remap", {"in": ids, "out": ids + 1}, rows=2, salt=7)
    _dump(tmp_path, "router-topk-m2", "topk", {"ids": ids}, rows=2)
    assert ro.case_names(str(tmp_path), []) == ["router-remap-m2", "router-topk-m2"]
    assert ro.case_names(str(tmp_path), ["router-topk-m2"]) == ["router-topk-m2"]
    manifest, arrays = ro.load_case(str(tmp_path), "router-remap-m2")
    assert manifest["salt"] == 7 and np.array_equal(arrays["out"], ids + 1) and arrays["in"].dtype == np.int32


def test_compare_topk_counts_order_sets_and_weight_bits():
    v_ids = np.array([[3, 1, 2], [0, 4, 5], [7, 8, 9]], dtype=np.int32)
    ts_ids = np.array([[3, 1, 2], [4, 0, 5], [7, 8, 6]], dtype=np.int32)
    v_w = np.array([[0.5, 0.25, 0.25], [0.4, 0.3, 0.3], [1, 1, 1]], dtype=np.float32)
    ts_w = v_w.copy()
    ts_w[0, 0] = np.nextafter(np.float32(0.5), np.float32(1))
    got = ro.compare_topk(ts_ids, ts_w, v_ids, v_w)
    assert (got["rows"], got["ids_rows_equal"], got["ids_sets_equal"]) == (3, 1, 2)
    # weights compare only where the ids match in order (row 0): 2 of its 3 equal bit for bit
    assert (got["weights_compared"], got["weights_bitwise_equal"]) == (3, 2)
    assert got["weights_max_abs"] == float(np.float32(ts_w[0, 0]) - np.float32(0.5))
    assert 0 < got["weights_max_rel"] < 1e-6


def test_compare_remap_and_sha256():
    assert ro.compare_remap(np.array([[1, 2], [3, 4]]), np.array([[1, 2], [3, 5]])) == {"routes": 4,
                                                                                       "routes_equal": 3}
    assert ro.sha256(np.zeros(2, np.int32)) == ro.sha256(np.zeros(2, np.int32))


def test_arguments_and_no_tokenspeed_import_before_the_run():
    a = ro.parse_args(["--dump-dir", "d", "--out-dir", "o", "router-topk-m450"])
    assert (a.dump_dir, a.out_dir, a.cases, a.json) == ("d", "o", ["router-topk-m450"], None)
    assert "tokenspeed_kernel" not in sys.modules
