#!/usr/bin/env python3
"""Device-free tests of dsv41_prefill_outputs.py: what runs before a GPU is touched (no torch import)."""

from __future__ import annotations

import sys

import pytest

import dsv41_prefill_outputs as po


def test_cases_parse_selected_and_draft():
    assert po.parse_case("32768:64:640") == ("selected", 32768, 64, 640)
    assert po.parse_case("draft:128:64") == ("draft", 128, 64)
    for bad in ("32768:64", "1:2:3:4", "draft:128", "draft:x:64", "0:64:640", "a:b:c", "draft:-1:64", ""):
        with pytest.raises(ValueError, match="TOKENS:HEADS:WIDTH, draft:REQUESTS:HEADS, serving:"):
            po.parse_case(bad)


def test_cases_parse_serving_and_wide():
    assert po.parse_case("serving:2560:0:1:64") == ("serving", 2560, 0, 1, 64)
    assert po.parse_case("serving:2048:3000:0:16") == ("serving", 2048, 3000, 0, 16)
    assert po.parse_case("wide:2560:64:640") == ("wide", 2560, 64, 640)
    for bad in ("serving:0:0:1:64", "serving:2560:0:1:0", "serving:2560:0:1", "serving:2560:-1:1:64",
                "wide:2560:64", "wide:0:64:640", "wide:2560:64:640:1"):
        with pytest.raises(ValueError, match="serving:TOKENS:START:RATIO:HEADS"):
            po.parse_case(bad)


def test_serving_rows_are_prefix_chunk_and_history():
    assert po.serving_rows(2560, 0, 1) == (0, 2560 + 2560)  # no prefix at position 0
    assert po.serving_rows(2560, 65536, 2) == (127, 127 + 2560 + (65536 + 2560) // 2)
    assert po.serving_rows(2048, 3000, 0) == (127, 127 + 2048)  # window only: no history rows


def test_case_file_names():
    assert po.case_file("out", "32768:64:640") == "out/32768_64_640.bin"
    assert po.case_file("/o", "draft:128:64") == "/o/draft_128_64.bin"


def test_check_rows_straddle_the_2gib_and_2_31_element_rows():
    # 64 heads x 512 BF16 = 64 KiB a token: 2 GiB at row 32768, 2**31 elements at row 65536
    assert po.check_rows(65537, 64) == [0, 1, 32767, 32768, 65535, 65536]
    assert po.check_rows(100000, 64) == [0, 1, 32767, 32768, 50000, 65535, 65536, 99998, 99999]
    assert po.check_rows(2560, 64) == [0, 1, 1280, 2558, 2559]  # offsets past the end are left out
    assert po.check_rows(1, 64) == [0]


def test_arguments():
    a = po.parse_args(["--out-dir", "o", "--check", "8192:64:640", "draft:4:64"])
    assert (a.out_dir, a.seed, a.check, a.strict, a.no_write) == ("o", 41, True, False, False)
    assert po.parse_args(["--out-dir", "o", "--strict", "serving:128:0:2:64"]).strict
    assert a.parsed == [("selected", 8192, 64, 640), ("draft", 4, 64)]
    for argv in (["8192:64:640"], ["--out-dir", "o"], ["--out-dir", "o", "8192:64"]):
        with pytest.raises(SystemExit):
            po.parse_args(argv)


def test_parse_args_imports_no_tokenspeed():
    po.parse_args(["--out-dir", "o", "1:16:128"])
    assert not any(m.startswith("tokenspeed_kernel") for m in sys.modules)
