#!/usr/bin/env python3
"""Unit tests for range_compare.py (standard library only)."""

from __future__ import annotations

import csv
import io
import json
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

import range_compare as rc


def write(name: str, text: str) -> Path:
    path = Path(tempfile.mkdtemp()) / name
    path.write_text(text)
    return path


def test_compare_verdicts() -> None:
    assert rc.compare((10, 9, 11), (5, 4, 6))["verdict"] == "higher"
    assert rc.compare((5, 4, 6), (10, 9, 11))["verdict"] == "lower"
    c = rc.compare((10, 8, 12), (11, 9, 13))
    assert c["verdict"] == "overlap"
    assert abs(c["ratio"] - 10 / 11) < 1e-12
    assert abs(c["lo"] - 8 / 13) < 1e-12 and abs(c["hi"] - 12 / 9) < 1e-12


def test_summarize_groups_and_nested_fields() -> None:
    rows = [{"B": 1, "s": {"x": 1.0}}, {"B": 1, "s": {"x": 3.0}}, {"B": 1, "s": {"x": 2.0}},
            {"B": 2, "s": {"x": 5.0}}]
    out = rc.summarize(rows, ["B"], ["s.x"])
    assert out[0] == {"B": 1, "s.x_n": 3, "s.x_median": 2.0, "s.x_min": 1.0, "s.x_max": 3.0}
    assert out[1]["s.x_median"] == 5.0 and out[1]["s.x_n"] == 1


def test_summarize_drop_above_leaves_out_and_counts_stalled_samples() -> None:
    rows = [{"id": "a", "s": [10.0, 12.0, 2.0e6, 11.0]}, {"id": "b", "s": [3.0e6, 4.0e6, 5.0]}]
    out = rc.summarize(rows, ["id"], ["s"], drop_above=1.0e5)
    assert out[0] == {"id": "a", "s_dropped": 1, "s_n": 3, "s_median": 11.0, "s_min": 10.0, "s_max": 12.0}
    assert out[1] == {"id": "b", "s_dropped": 2, "s_n": 1, "s_median": 5.0, "s_min": 5.0, "s_max": 5.0}
    assert "s_dropped" not in rc.summarize(rows, ["id"], ["s"])[0]
    # only the metrics named (the CLI's --metric): a --product of other units keeps its values
    rows = [{"id": "a", "s": [1.0, 9.0], "p": 50.0}, {"id": "a", "s": [2.0], "p": 70.0}]
    out = rc.summarize(rows, ["id"], ["s", "p"], drop_above=5.0, drop_metrics=["s"])
    assert out == [{"id": "a", "s_dropped": 1, "s_n": 2, "s_median": 1.5, "s_min": 1.0, "s_max": 2.0,
                    "p_n": 2, "p_median": 60.0, "p_min": 50.0, "p_max": 70.0}]


def test_cli_drop_above_counts_per_group_and_spares_products(tmp_path, capsys) -> None:
    table = tmp_path / "t.json"
    table.write_text(json.dumps([{"id": "a", "us": [10.0, 2.0e6, 12.0], "x": 3.0, "y": 1.0e6}]))
    assert rc.main(["summarize", str(table), "--key", "id", "--metric", "us", "--product", "xy=x*y",
                    "--drop-above", "1e5"]) == 0
    out = list(csv.DictReader(io.StringIO(capsys.readouterr().out)))
    summary = rc.summarize([{"id": "a", "us": [1.0, 9.0]}, {"id": "b", "us": [9.0, 9.0, 2.0]}], ["id"], ["us"], 5.0)
    step = rc.weighted_rows(summary, ["id"], ["us"], {"step": [("^a$", 2.0), ("^b$", 1.0)]})
    assert step == [{"id": "step", "us_dropped": 3, "us_n": 1, "us_median": 4.0, "us_min": 4.0, "us_max": 4.0}]
    assert out == [{"id": "a", "us_dropped": "1", "us_n": "2", "us_median": "11.0", "us_min": "10.0", "us_max": "12.0",
                    "xy_n": "1", "xy_median": "3000000.0", "xy_min": "3000000.0", "xy_max": "3000000.0"}]


def test_dotted_keys_resolve() -> None:
    row = {"c": 1, "summary": {"Spec. Accept Rate": 0.75, "rps": 2.0, "a": {"b": 1.0}, "a.b": 9.0,
                               "Spec. Accept Length": {"p50": 3.5}}}
    assert rc.field(row, "summary.Spec. Accept Rate") == 0.75
    assert rc.field(row, "summary.Spec. Accept Length.p50") == 3.5
    assert rc.field(row, "summary.rps") == 2.0
    assert rc.field(row, "summary.a.b") == 1.0  # a path that resolved by splitting at every dot is unchanged
    assert rc.field(row, "summary.Spec. Accept") is None and rc.field(row, "summary.Spec") is None
    j = write("r.json", json.dumps({"results": [
        {"c": 1, "summary": {"Spec. Accept Rate": r, "rps": 1.0}} for r in (0.7, 0.8, 0.75)]}))
    out = run_summarize([str(j), "--rows-field", "results", "--key", "c", "--metric", "summary.Spec. Accept Rate"])
    assert out == ("c,summary.Spec. Accept Rate_n,summary.Spec. Accept Rate_median,summary.Spec. Accept Rate_min,"
                   "summary.Spec. Accept Rate_max\r\n1,3,0.75,0.7,0.8\r\n")


def test_compare_csv_tables_with_scale_and_single_values() -> None:
    a = write("a.csv", "L,B,tok_median,tok_min,tok_max\n8192,1,100,99,101\n8192,4,400,390,410\n")
    b = write("b.json", json.dumps({"summary": [{"L": 8192, "B": 1, "tok": 50}]}))
    _, ta = rc.load_table(f"A={a}", ["L", "B"], None)
    _, tb = rc.load_table(f"B={b}", ["L", "B"], "summary")
    rows = rc.compare_tables({"A": ta, "B": tb}, "tok", [("A", "B")], {"B": 2.0})
    assert rows[0]["key"] == (8192, 1)
    assert rows[0]["values"]["B"] == (100.0, 100.0, 100.0)
    assert rows[0]["ratios"]["A/B"]["verdict"] == "overlap"
    assert rows[1]["ratios"]["A/B"] is None


def test_pool_alias_where() -> None:
    a = write("a.csv", "batch_size,v_median,v_min,v_max\n4,10,9,11\n")
    b = write("b.csv", "batch_size,v_median,v_min,v_max\n4,14,13,20\n")
    n = write("n.csv", "L,B,v_median,v_min,v_max\n8192,4,1,1,1\n50000,4,5,5,5\n")
    _, pooled = rc.load_table(f"P={a}+{b}", ["B"], None, "v", {"batch_size": "B"})
    assert rc.stat(pooled[(4,)], "v") == (12.0, 9.0, 20.0)
    _, nat = rc.load_table(f"N={n}", ["B"], None, "v", {}, rc.parse_where(["L=50000"]))
    assert rc.stat(nat[(4,)], "v") == (5.0, 5.0, 5.0)


def test_summarize_cli_where_regex_and_one_group() -> None:
    j = write("b.json", json.dumps({"results": [
        {"phase": "warmup-1", "summary": {"rps": 9.0}}, {"phase": "measured-1", "summary": {"rps": 1.0}},
        {"phase": "measured-2", "summary": {"rps": 3.0}}, {"phase": "measured-3", "summary": {"rps": 2.0}}]}))
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc.main(["summarize", str(j), "--rows-field", "results", "--key", "", "--metric", "summary.rps",
                 "--where", "phase~^measured", "--format", "json"])
    assert json.loads(buf.getvalue()) == [{"summary.rps_n": 3, "summary.rps_median": 2.0,
                                           "summary.rps_min": 1.0, "summary.rps_max": 3.0}]


def test_key_divide_aligns_per_rank_batch() -> None:
    a = write("a.csv", "B,v_median,v_min,v_max\n8,80,80,80\n")
    b = write("b.csv", "B,v_median,v_min,v_max\n16,120,120,120\n")
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc.main(["compare", "--key", "B", "--metric", "v", "--table", f"E4={a}", "--table", f"E8={b}",
                 "--key-divide", "E4=B/4", "--key-divide", "E8=B/8", "--scale", "E4=0.25", "--scale", "E8=0.125",
                 "--ratio", "E4/E8", "--format", "json"])
    row = json.loads(buf.getvalue())[0]
    assert row["key"] == [2] and abs(row["ratios"]["E4/E8"]["ratio"] - 20 / 15) < 1e-12


def test_cli_markdown() -> None:
    a = write("a.csv", "B,v_median,v_min,v_max\n1,10,9,11\n")
    b = write("b.csv", "B,v_median,v_min,v_max\n1,5,4,6\n")
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc.main(["compare", "--key", "B", "--metric", "v", "--table", f"A={a}", "--table", f"B={b}",
                 "--ratio", "A/B", "--bounds"])
    line = buf.getvalue().splitlines()[2]
    assert line == "| 1 | 10.0 [9.0,11.0] | 5.0 [4.0,6.0] | 2.00 [1.50,2.75] higher |"


def test_duplicate_keys_are_refused_unless_pooled() -> None:
    a = write("a.csv", "B,v\n1,10\n1,30\n")
    b = write("b.csv", "B,v\n1,20\n")
    try:
        rc.load_table(f"A={a}", ["B"], None, "v")
    except ValueError as exc:
        assert "several rows" in str(exc)
    else:
        raise AssertionError("duplicate keys must be refused")
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc.main(["compare", "--key", "B", "--metric", "v", "--table", f"A={a}", "--table", f"B={b}",
                 "--ratio", "A/B", "--pool", "--bounds"])
    # pooled A: median of 10 and 30 = 20, range [10, 30]; against B = 20
    assert buf.getvalue().splitlines()[2] == "| 1 | 20.0 [10.0,30.0] | 20.0 | 1.00 [0.50,1.50] overlap |"


def test_where_is_one_filter_with_clear_errors() -> None:
    rows = [{"L": 8192, "B": 1}, {"L": 50000, "B": 1}, {"B": 2}]
    where = rc.parse_where(["L=50000"])
    assert [r for r in rows if rc.keep(r, where)] == rows[1:]
    assert [r for r in rows if rc.keep(r, rc.parse_where(["L~^8"]))] == [rows[0], rows[2]]
    for bad in (["bad"], ["v~("]):
        try:
            rc.parse_where(bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    a = write("w.csv", "B,v\n1,10\n")
    for argv in (["summarize", str(a), "--key", "B", "--metric", "v", "--where", "bad"],
                 ["compare", "--key", "B", "--metric", "v", "--table", f"A={a}", "--where", "v~("]):
        try:
            rc.main(argv)
        except SystemExit as exc:
            assert exc.code == 2
        else:
            raise AssertionError(argv)


# Fixture and outputs for --metric: PINNED_* were produced by range_compare.py at toolkit commit
# 381de41a29794b22e1fa3e5c22f77a4084eaf7a7 (compare took one --metric then) on these two tables.
METRIC_A = "B,v_median,v_min,v_max,w_median,w_min,w_max\n1,10,9,11,3,2,4\n2,20,19,21,6,5,7\n"
METRIC_B = "B,v_median,v_min,v_max,w\n1,5,4,6,3\n2,30,25,35,4\n"
PINNED_SINGLE_MD = '| B | A med [min,max] | B med [min,max] | A/B |\n|---|---|---|---|\n| 1 | 10.0 [9.0,11.0] | 5.0 [4.0,6.0] | 2.00 [1.50,2.75] higher |\n| 2 | 20.0 [19.0,21.0] | 30.0 [25.0,35.0] | 0.67 [0.54,0.84] lower |\n'
PINNED_SINGLE_JSON = '[\n {\n  "key": [\n   1\n  ],\n  "values": {\n   "A": [\n    10.0,\n    9.0,\n    11.0\n   ],\n   "B": [\n    5.0,\n    4.0,\n    6.0\n   ]\n  },\n  "ratios": {\n   "A/B": {\n    "ratio": 2.0,\n    "lo": 1.5,\n    "hi": 2.75,\n    "verdict": "higher"\n   }\n  }\n },\n {\n  "key": [\n   2\n  ],\n  "values": {\n   "A": [\n    20.0,\n    19.0,\n    21.0\n   ],\n   "B": [\n    30.0,\n    25.0,\n    35.0\n   ]\n  },\n  "ratios": {\n   "A/B": {\n    "ratio": 0.6666666666666666,\n    "lo": 0.5428571428571428,\n    "hi": 0.84,\n    "verdict": "lower"\n   }\n  }\n }\n]\n'


def run_compare(*metrics: str, fmt: str = "md", bounds: bool = True) -> str:
    a, b = write("a.csv", METRIC_A), write("b.csv", METRIC_B)
    argv = ["compare", "--key", "B", "--table", f"A={a}", "--table", f"B={b}", "--ratio", "A/B", "--format", fmt]
    for m in metrics:
        argv += ["--metric", m]
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc.main(argv + (["--bounds"] if bounds else []))
    return buf.getvalue()


def test_single_metric_is_byte_identical_to_381de41() -> None:
    assert run_compare("v") == PINNED_SINGLE_MD
    assert run_compare("v", fmt="json", bounds=False) == PINNED_SINGLE_JSON


def test_repeated_metric_prints_every_table_in_order() -> None:
    out = run_compare("w", "v")
    w_table = ("| B | A med [min,max] | B med [min,max] | A/B |\n|---|---|---|---|\n"
               "| 1 | 3.0 [2.0,4.0] | 3.0 | 1.00 [0.67,1.33] overlap |\n"
               "| 2 | 6.0 [5.0,7.0] | 4.0 | 1.50 [1.25,1.75] higher |\n")
    assert out == "### w\n\n" + w_table + "\n### v\n\n" + PINNED_SINGLE_MD
    data = json.loads(run_compare("w", "v", fmt="json", bounds=False))
    assert list(data) == ["w", "v"]
    assert data["v"] == json.loads(PINNED_SINGLE_JSON)
    assert [r["ratios"]["A/B"]["verdict"] for r in data["w"]] == ["overlap", "higher"]


def test_repeated_metric_is_refused_twice() -> None:
    try:
        run_compare("v", "v")
    except SystemExit as exc:
        assert exc.code == 2
    else:
        raise AssertionError("a metric given twice must be refused")



def test_consensus_agreement_disagreement_and_one_overlap() -> None:
    hi, lo, ov = ({"verdict": v} for v in ("higher", "lower", "overlap"))
    assert rc.consensus([hi, hi, hi]) == {"verdict": "higher", "n": 3}
    assert rc.consensus([lo, None, lo]) == {"verdict": "lower", "n": 2}
    assert rc.consensus([hi, lo]) == {"verdict": "no verdict", "n": 2}
    assert rc.consensus([hi, hi, ov]) == {"verdict": "no verdict", "n": 3}
    assert rc.consensus([ov, ov]) == {"verdict": "no verdict", "n": 2}
    assert rc.consensus([None, None]) == {"verdict": None, "n": 0}


# Three tables over B=1..4: C agrees with A at B=1 (both above B), overlaps B at B=2, sits on the
# other side of B at B=3 (disagreement) and lacks B=4 (left out of the consensus).
CONS_A = "B,v_median,v_min,v_max\n1,10,9,11\n2,10,9,11\n3,10,9,11\n4,10,9,11\n"
CONS_B = "B,v_median,v_min,v_max\n1,5,4,6\n2,5,4,6\n3,5,4,6\n4,5,4,6\n"
CONS_C = "B,v_median,v_min,v_max,w\n1,8,7,8.5,1\n2,5.5,5,6,1\n3,3,2,3.5,1\n"


def run_consensus(*extra: str, fmt: str = "md") -> str:
    a, b, c = write("a.csv", CONS_A), write("b.csv", CONS_B), write("c.csv", CONS_C)
    argv = ["compare", "--key", "B", "--metric", "v", "--table", f"A={a}", "--table", f"B={b}",
            "--table", f"C={c}", "--ratio", "A/B", "--ratio", "C/B", "--format", fmt, *extra]
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc.main(argv)
    return buf.getvalue()


def test_cli_consensus_column_markdown_and_json() -> None:
    lines = run_consensus("--consensus", "all=A/B,C/B", "--consensus", "AB=A/B").splitlines()
    assert lines[0] == "| B | A med [min,max] | B med [min,max] | C med [min,max] | A/B | C/B | all | AB |"
    assert [line.rsplit("|", 3)[1:3] for line in lines[2:]] == [
        [" higher ", " higher "], [" no verdict ", " higher "], [" no verdict ", " higher "], [" higher ", " higher "]]
    data = json.loads(run_consensus("--consensus", "all=A/B,C/B", fmt="json"))
    assert [r["consensus"]["all"] for r in data] == [
        {"verdict": "higher", "n": 2}, {"verdict": "no verdict", "n": 2}, {"verdict": "no verdict", "n": 2},
        {"verdict": "higher", "n": 1}]
    only_c = json.loads(run_consensus("--consensus", "c=C/B", fmt="json"))
    assert only_c[3]["consensus"]["c"] == {"verdict": None, "n": 0}
    assert run_consensus("--consensus", "c=C/B").splitlines()[5].endswith("| - | - |")


def test_consensus_with_repeated_metric() -> None:
    a, b = write("a.csv", METRIC_A), write("b.csv", METRIC_B)
    argv = ["compare", "--key", "B", "--table", f"A={a}", "--table", f"B={b}", "--ratio", "A/B",
            "--ratio", "B/A", "--metric", "w", "--metric", "v", "--consensus", "both=A/B,B/A"]
    for fmt in ("md", "json"):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc.main(argv + ["--format", fmt])
        out = buf.getvalue()
        if fmt == "md":
            assert out.count("| both |") == 2 and out.startswith("### w\n")
            assert out.rstrip().endswith("0.67 lower | 1.50 higher | no verdict |")
        else:
            data = json.loads(out)
            assert [r["consensus"]["both"]["verdict"] for r in data["w"]] == ["no verdict", "no verdict"]


def test_consensus_option_errors() -> None:
    for spec in ("bad", "x=", "x=A/C", "A/B=A/B", "=A/B"):
        try:
            run_consensus("--consensus", spec)
        except SystemExit as exc:
            assert exc.code == 2
        else:
            raise AssertionError(spec)
    try:
        run_consensus("--consensus", "x=A/B", "--consensus", "x=C/B")
    except SystemExit as exc:
        assert exc.code == 2
    else:
        raise AssertionError("a consensus name given twice must be refused")


def test_without_consensus_output_is_byte_identical_to_40f9d01() -> None:
    # Pinned at 40f9d01958ce65942a78ef66a5a9e3075068873c, which had no --consensus.
    assert run_compare("v") == PINNED_SINGLE_MD
    assert run_compare("v", fmt="json", bounds=False) == PINNED_SINGLE_JSON
    assert "consensus" not in run_consensus(fmt="json") and run_consensus().count("|") == 7 * 6


def run_summarize(args: list[str]) -> str:
    buf = io.StringIO()
    with redirect_stdout(buf):
        assert rc.main(["summarize", *args]) == 0
    return buf.getvalue()


def test_summarize_product_metric() -> None:
    path = write("b.json", json.dumps({"results": [
        {"c": 1, "phase": "measured-1", "summary": {"tpot": 3.0, "acc": 5.0}},
        {"c": 1, "phase": "measured-2", "summary": {"tpot": 2.0, "acc": 4.0}},
        {"c": 1, "phase": "measured-3", "summary": {"tpot": 4.0}},
        {"c": 1, "phase": "measured-4", "summary": {"tpot": 4.0, "acc": "n/a"}},
    ]}))
    args = [str(path), "--rows-field", "results", "--key", "c", "--metric", "summary.tpot"]
    (row,) = json.loads(run_summarize(args + ["--product", "step=summary.tpot*summary.acc", "--format", "json"]))
    # missing and non-numeric factors give no product and are not counted
    assert row["step_n"] == 2 and row["step_median"] == 11.5
    assert row["step_min"] == 8.0 and row["step_max"] == 15.0
    assert row["summary.tpot_n"] == 4
    head, line = run_summarize(args + ["--product", "step=summary.tpot*summary.acc"]).splitlines()
    assert head.split(",")[-4:] == ["step_n", "step_median", "step_min", "step_max"] and line.endswith(",2,11.5,8.0,15.0")
    # without --product the output is that of the tool before the option
    assert run_summarize(args) == "c,summary.tpot_n,summary.tpot_median,summary.tpot_min,summary.tpot_max\r\n1,4,3.5,2.0,4.0\r\n"
    for bad in (["bad"], ["x=a"], ["=a*b"], ["x=a*"]):
        try:
            rc.parse_products(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"bad --product {bad} accepted")
    for name in ("summary.tpot", "c", "phase"):  # a --metric, a --key, an input field
        try:
            run_summarize(args + ["--product", f"{name}=summary.tpot*summary.acc"])
        except SystemExit as exc:
            assert exc.code == 2
        else:
            raise AssertionError(f"--product name {name!r} collision accepted")
    try:
        run_summarize(args + ["--product", "s=summary.tpot*summary.acc", "--product", "s=summary.acc*summary.acc"])
    except SystemExit as exc:
        assert exc.code == 2
    else:
        raise AssertionError("a --product name given twice must be refused")


# ---------------------------------------------------------------- intervals of a ratio of medians

WON = [110.0, 111.0, 112.0, 113.0, 114.0]
REF = [100.0, 101.0, 102.0, 103.0, 104.0]


def test_percentile_and_bootstrap_are_fixed_by_seed() -> None:
    assert rc.percentile([1.0, 2.0, 3.0, 4.0], 0.5) == 2.5 and rc.percentile([5.0], 0.975) == 5.0
    assert rc.percentile([4.0, 1.0, 3.0, 2.0], 0.25) == 1.75 and rc.percentile([], 0.5) is None
    assert rc.bootstrap_ratio(WON, REF) == rc.bootstrap_ratio(WON, REF)
    assert rc.bootstrap_ratio_paired({1: 1.0}, {2: 1.0}) is None


def test_bootstrap_bounds_at_small_n_and_the_minimum() -> None:
    # n = 3: a resampled median is the side's smallest value with probability 7/27 (two or three of three
    # draws), so min(X)/max(REF) holds 49/729 = 6.7 % of the ratios and is the 2.5th percentile exactly;
    # symmetrically max(X)/min(REF) is the 97.5th
    x, ref = [110.0, 111.0, 112.0], [100.0, 101.0, 102.0]
    assert rc.bootstrap_ratio(x, ref, min_n=3) == (110 / 102, 112 / 100)
    # n = 1: the interval is the point ratio, which is why the default minimum refuses it
    assert rc.bootstrap_ratio([101.0], [100.0], min_n=1) == (1.01, 1.01)
    for a, b in (([101.0], [100.0]), (x, ref), (WON[:4], REF)):
        try:
            rc.bootstrap_ratio(a, b)
        except ValueError as exc:
            assert "below the minimum 5" in str(exc)
        else:
            raise AssertionError(f"n = {len(a)}/{len(b)} must be refused")
    try:
        rc.bootstrap_ratio(WON, [0.0] + REF[1:])
    except ValueError as exc:
        assert "0 value" in str(exc)
    else:
        raise AssertionError("a 0 reference value must be refused")


def test_interval_verdict_flags_and_rerun() -> None:
    assert [rc.interval_verdict(*ci) for ci in ((1.01, 1.2), (0.8, 0.99), (0.9, 1.1), (1.0, 1.1))] == [
        "higher", "lower", "no verdict", "no verdict"]
    assert rc.combine_flags("higher", [False, False]) == "higher"
    assert rc.combine_flags("higher", [False, None]) == "incomplete"
    assert rc.combine_flags("higher", [None, True]) == "flagged"
    assert rc.final_word("won", "lost") == "won" and rc.final_word("flagged", None) == "flagged"
    assert rc.final_word("flagged", "lost") == "lost" and rc.final_word("flagged", "flagged") == "no verdict"


def test_load_reps_keys_repetitions_and_refuses_a_repeated_index() -> None:
    j = write("b.json", json.dumps({"results": [
        {"phase": "warmup-1", "c": 1, "s": {"v": 9.0}}, {"phase": "measured-1", "c": 1, "s": {"v": 1.0}},
        {"phase": "measured-2", "c": 1, "s": {"v": 3.0}}, {"phase": "measured-1", "c": 2, "s": {"v": 5.0}}]}))
    label, reps = rc.load_reps(f"A={j}", ["c"], "results", "s.v", "phase", rc.parse_where(["phase~^measured-"]))
    assert label == "A" and reps == {(1,): {"measured-1": 1.0, "measured-2": 3.0}, (2,): {"measured-1": 5.0}}
    try:  # without the key, measured-1 of c=1 and of c=2 are one point
        rc.load_reps(f"A={j}", [], "results", "s.v", "phase", rc.parse_where(["phase~^measured-1"]))
    except ValueError as exc:
        assert "twice" in str(exc)
    else:
        raise AssertionError("a repeated repetition index must be refused")


if __name__ == "__main__":
    # Several tests take pytest's tmp_path and capsys fixtures, so the file runs through pytest either way.
    import pytest as _pytest

    raise SystemExit(_pytest.main([__file__, "-q"]))
    print("ok")


# A tokenspeed_kernel.benchmark.ci result (the fields read): per case its harness samples and the Proton profile's
# kernels with their device-time p50.
def bench_doc(scale: float) -> dict:
    def case(cid, samples, kernels):
        return {"id": cid, "result": {"status": "success", "samples_us": samples},
                "profile": {"kernels": [{"name": n, "device_time_us": {"p50": p * scale}} for n, p in kernels]}}
    return {"schema_version": 1, "cases": [
        case("dsv41/rope_0", [10.0, 12.0, 11.0], [("attn_main", 8.0), ("attn_reduce", 1.0)]),
        case("dsv41/rope_1", [20.0, 22.0, 21.0], [("attn_main", 18.0), ("attn_reduce", 2.0)]),
        case("dsv41/rope_2", [30.0, 33.0], [("attn_main", 28.0)]),
        {"id": "dsv41/failed", "result": {"status": "error", "samples_us": []}},
    ]}


def test_summarize_list_metric_list_sum_and_weighted_sum() -> None:
    path = write("base.json", json.dumps(bench_doc(1.0)))
    args = [str(path), "--rows-field", "cases", "--key", "id", "--metric", "result.samples_us",
            "--list-sum", "attn=profile.kernels:device_time_us.p50:name~^attn_main$",
            "--list-sum", "all=profile.kernels:device_time_us.p50", "--format", "json"]
    rows = {r["id"]: r for r in json.loads(run_summarize(args))}
    # a list-valued metric: each sample is one value
    r0 = rows["dsv41/rope_0"]
    assert (r0["result.samples_us_n"], r0["result.samples_us_median"], r0["result.samples_us_min"],
            r0["result.samples_us_max"]) == (3, 11.0, 10.0, 12.0)
    assert r0["attn_median"] == 8.0 and r0["all_median"] == 9.0 and r0["attn_n"] == 1
    # no profile, no samples: not counted
    f = rows["dsv41/failed"]
    assert f["result.samples_us_n"] == 0 and f["attn_n"] == 0 and f["attn_median"] is None
    # a step of 2 + 18 + 20 calls (terms of one name add up), the regexes each matching one case
    step = ["--weighted-sum", "step=rope_0$*2", "--weighted-sum", "step=rope_2$*18", "--weighted-sum", "step=rope_1$*20"]
    rows = {r["id"]: r for r in json.loads(run_summarize(args + step))}
    s = rows["step"]
    assert s["attn_median"] == 2 * 8.0 + 18 * 28.0 + 20 * 18.0 and s["attn_n"] == 1
    assert s["result.samples_us_median"] == 2 * 11.0 + 18 * 31.5 + 20 * 21.0
    assert s["result.samples_us_min"] == 2 * 10.0 + 18 * 30.0 + 20 * 20.0 and s["result.samples_us_n"] == 2
    # two such summaries compared case by case and per step
    head = write("head.json", json.dumps(bench_doc(0.5)))
    tables = []
    for label, p in (("base", path), ("head", head)):
        out = write(f"{label}.csv", run_summarize([str(p)] + args[1:-2] + step))
        tables += ["--table", f"{label}={out}"]
    buf = io.StringIO()
    with redirect_stdout(buf):
        assert rc.main(["compare", "--key", "id", "--metric", "attn", *tables, "--ratio", "head/base",
                        "--format", "json"]) == 0
    got = {r["key"][0]: r["ratios"]["head/base"] for r in json.loads(buf.getvalue())}
    assert got["step"]["ratio"] == 0.5 and got["dsv41/rope_2"]["ratio"] == 0.5 and got["dsv41/failed"] is None
    # refusals: a regex matching no case or several, a name that is a case, a bad spec, a name collision
    for bad in (["--weighted-sum", "s=nothing*2"], ["--weighted-sum", "s=rope*2"],
                ["--weighted-sum", "dsv41/rope_0=rope_1$*1"], ["--weighted-sum", "s=rope_1$"],
                ["--list-sum", "x=profile.kernels"], ["--list-sum", "x=a:b:name"], ["--list-sum", "attn=a:b"],
                ["--list-sum", "x=a:b:name~("]):
        try:
            run_summarize(args + bad)
        except SystemExit as exc:
            assert exc.code == 2
        else:
            raise AssertionError(f"{bad} accepted")
    try:
        run_summarize([str(path), "--rows-field", "cases", "--key", "id,result.status", "--metric", "result.samples_us",
                       "--weighted-sum", "s=rope_1$*1"])
    except SystemExit as exc:
        assert exc.code == 2
    else:
        raise AssertionError("--weighted-sum with a two-column key accepted")
    # without the options the output is that of the tool before them for a scalar metric
    assert run_summarize([str(path), "--rows-field", "cases", "--key", "id", "--metric", "result.status"]).startswith(
        "id,result.status_n,")


def test_read_rows_reads_json_lines(tmp_path) -> None:
    """A .jsonl input is one row a line (concatenated one-object results)."""
    p = tmp_path / "runs.jsonl"
    p.write_text('{"mode": "walk", "p50_us": 10.0}\n\n{"mode": "walk", "p50_us": 12.0}\n')
    rows = rc.read_rows(p)
    assert [r["p50_us"] for r in rows] == [10.0, 12.0]
    out = rc.summarize(rows, ["mode"], ["p50_us"])
    assert out[0]["p50_us_median"] == 11.0 and out[0]["p50_us_n"] == 2


def test_one_case_json_object_is_one_row(tmp_path) -> None:
    """ONE_ROW_RULE: amd_kernels_bench.py --out of one case writes a bare object (several cases a list); without
    --rows-field it is one row. An object holding a list of objects is still refused, and --rows-field reads it."""
    one = {"kernel": "vLLM wo_a: grouped-mxfp8", "subcommand": "wo-a", "rows": 450, "case": "w450-grouped-mxfp8-graph",
           "p50_us": 33.7, "min_us": 33.1, "max_us": 35.0, "samples_us": [33.1, 33.7, 35.0],
           "layout": {"rows": 450, "groups": 8}, "check": {"max_abs": 0.0}, "runtime": {"torch": "2.9"}}
    p = tmp_path / "wo-a.json"
    p.write_text(json.dumps(one) + "\n")
    assert rc.read_rows(p) == [one]
    out = run_summarize([str(p), "--key", "case", "--metric", "samples_us"])
    assert out.splitlines()[1] == "w450-grouped-mxfp8-graph,3,33.7,33.1,35.0"  # n, median, min, max
    listed = tmp_path / "two.json"
    listed.write_text("[" + json.dumps(one) + ",\n" + json.dumps({**one, "case": "w450-b", "p50_us": 30.0}) + "]\n")
    assert [r["case"] for r in rc.read_rows(listed)] == ["w450-grouped-mxfp8-graph", "w450-b"]
    holder = tmp_path / "holder.json"
    holder.write_text(json.dumps({"cases": [one], "meta": {"seed": 1}}))
    try:
        rc.read_rows(holder)
        raise AssertionError("a JSON object holding a list of objects was read as one row")
    except ValueError as error:
        assert "name the list with --rows-field" in str(error)
    assert rc.read_rows(holder, "cases") == [one]


def test_jsonl_rows_are_one_object_a_line(tmp_path):
    p = tmp_path / "runs.jsonl"
    p.write_text('{"case": "a", "p50_us": 2.0}\n\n{"case": "b", "p50_us": 3.0}\n')
    assert rc.read_rows(p) == [{"case": "a", "p50_us": 2.0}, {"case": "b", "p50_us": 3.0}]
    try:  # a JSON line is one row: --rows-field has nothing to descend into
        rc.read_rows(p, "cases")
        raise AssertionError("--rows-field read a .jsonl file")
    except ValueError as error:
        assert "--rows-field does not apply" in str(error)


def test_fit_plane_recovers_an_exact_plane_and_refuses_too_few_or_singular_points() -> None:
    """fit_plane: y = a + b x1 + c x2 by least squares (kernel_components.py's dp_padding fits and petit_layer.py
    --stage-balance's per-rank stage fits use it); None below 4 points or when x2 is a multiple of x1."""
    pts = [(x1, x2, 5.0 + 2.0 * x1 + 3.0 * x2) for x1, x2 in ((1, 0), (2, 1), (3, 5), (4, 2), (7, 3))]
    a, b, c = rc.fit_plane(pts)
    assert abs(a - 5.0) < 1e-9 and abs(b - 2.0) < 1e-9 and abs(c - 3.0) < 1e-9
    assert rc.fit_plane(pts[:3]) is None
    assert rc.fit_plane([(x, 2 * x, float(x)) for x in range(6)]) is None


def test_fit_lines_per_group_from_case_ids(tmp_path) -> None:
    """fit: a least-squares line of a summary's medians against a number read from the key, one per group."""
    import subprocess
    import sys

    HERE = Path(__file__).resolve().parent
    rows = [{"id": f"x/prefill-r{r}-s{s}", "k_median": 10.0 * r + 0.5 * s / 1000} for r in (1, 2)
            for s in (0, 32768, 147456)]
    rows.append({"id": "x/prefill-r2-s294912", "k_median": 20.0 + 0.5 * 294.912 + 3.0})
    path = tmp_path / "s.json"
    path.write_text(json.dumps(rows))
    out = rc.fit_groups(rc.read_rows(path), "k", ("id", r"-s(\d+)$"), ("id", r"/(.*)-s\d+$"), [121934.0])
    assert [o["group"] for o in out] == ["prefill-r1", "prefill-r2"]
    one, two = out
    assert one["n"] == 3 and abs(one["intercept"] - 10.0) < 1e-9 and abs(one["slope"] - 0.0005) < 1e-12
    assert abs(one["r2"] - 1.0) < 1e-12 and one["max_abs_residual"] < 1e-9 and one["x"] == "0,32768,147456"
    assert abs(one["at_121934"] - (10.0 + 0.5 * 121.934)) < 1e-9
    assert two["n"] == 4 and two["slope"] > 0.0005 and two["r2"] < 1.0
    try:
        rc.fit_line([1.0, 1.0], [2.0, 3.0])
        raise AssertionError("one distinct x fitted")
    except ValueError:
        pass
    r = subprocess.run([sys.executable, str(HERE / "range_compare.py"), "fit", str(path), "--metric", "k",
                        "--x", r"id~-s(\d+)$", "--group", r"id~/(.*)-s\d+$", "--predict", "0", "--format", "json"],
                       capture_output=True, text=True, check=True)
    assert [o["group"] for o in json.loads(r.stdout)] == ["prefill-r1", "prefill-r2"]
    bad = subprocess.run([sys.executable, str(HERE / "range_compare.py"), "fit", str(path), "--metric", "k",
                          "--x", "id~-s\\d+$"], capture_output=True, text=True)
    assert bad.returncode == 2 and "needs a group" in bad.stderr
    one_x = tmp_path / "one.json"
    one_x.write_text(json.dumps([{"id": "x/a-s0", "k_median": 1.0}, {"id": "x/b-s0", "k_median": 2.0},
                                 {"id": "x/b-s8", "k_median": 3.0}]))
    try:
        rc.fit_groups(rc.read_rows(one_x), "k", ("id", r"-s(\d+)$"), ("id", r"/(.*)-s\d+$"), [])
        raise AssertionError("a group with one distinct x fitted")
    except ValueError as error:
        assert "fit group 'a'" in str(error)


def test_pivot_grids_of_a_compare(tmp_path, capsys) -> None:
    """pivot: compare --format json rows laid out as grids, r2-idx-route's route_grid_tables.py layouts byte for byte
    (its `decode` output on this fixture, a grid point missing; its `prefill` layout by --split), '-' for a missing
    ratio, and the refusals."""
    def table(name, key, rows):
        p = tmp_path / f"{name}.csv"
        with open(p, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(key + ["us_median", "us_min", "us_max"])
            w.writerows(rows)
        return p
    one, two = [], []
    for sel in ("dense", "source"):
        for b in (1, 2, 12):
            for ctx in (1024, 65536):
                if sel == "source" and b == 12 and ctx == 65536:
                    continue  # a point the grid lacks
                base = 30.0 + b * (ctx / 1024) ** 0.5
                one.append([sel, b, ctx, base, base * 0.98, base * 1.02])
                f = 1.6 if b == 2 else 0.6
                two.append([sel, b, ctx, base * f, base * f * 0.99, base * f * 1.01])
    key = ["selection", "batch", "context_length"]
    t1, t2 = table("one", key, one), table("two", key, two)
    assert rc.main(["compare", "--key", ",".join(key), "--metric", "us", "--table", f"one={t1}", "--table",
                    f"two={t2}", "--ratio", "two/one", "--ratio", "one/one", "--format", "json"]) == 0
    cmp = tmp_path / "decode.json"
    cmp.write_text(capsys.readouterr().out)
    assert rc.main(["pivot", str(cmp), "--value", "one", "--axes", "requests \\ context",
                    "--value-name", "one-level us"]) == 0
    block = ("| requests \\ context | 1024 | 65536 | largest two/one, one/one |\n|---|---|---|---|\n"
             "| 1 | 31 0.60 1.00 | 38 0.60 1.00 | 0.60 1.00 |\n| 2 | 32 1.60! 1.00 | 46 1.60! 1.00 | 1.60 1.00 |\n")
    assert capsys.readouterr().out == (
        "\n#### dense: one-level us, two/one, one/one\n\n" + block
        + "| 12 | 42 0.60 1.00 | 126 0.60 1.00 | 0.60 1.00 |\n\n"
        "dense two/one: 6 points, verdicts {'higher': 2, 'lower': 4}, ratio of medians 0.600 .. 1.600\n\n"
        "dense one/one: 6 points, verdicts {'overlap': 6}, ratio of medians 1.000 .. 1.000\n\n"
        "#### source: one-level us, two/one, one/one\n\n" + block
        + "| 12 | 42 0.60 1.00 |  | 0.60 1.00 |\n\n"
        "source two/one: 5 points, verdicts {'higher': 2, 'lower': 3}, ratio of medians 0.600 .. 1.600\n\n"
        "source one/one: 5 points, verdicts {'overlap': 5}, ratio of medians 1.000 .. 1.000\n")
    # the prefill layout: one key field split by a regex; numeric axes in numeric order; a missing ratio is '-'
    rows = [{"key": [f"prefill-csa2-r{r}-s{s}"], "values": {"one": [100.0 + s, 99.0, 101.0 + s],
                                                           "p2l": [50.0, 49.0, 51.0] if s else None},
             "ratios": {"p2l/one": {"ratio": 50.0 / (100.0 + s), "lo": 0.4, "hi": 0.6, "verdict": "lower"} if s else None}}
            for r in (8192, 4096) for s in (32768, 0)]
    pre = tmp_path / "prefill.json"
    pre.write_text(json.dumps(rows))
    out = rc.pivot_tables(json.loads(pre.read_text()), "one", r"prefill-(.*)-r(\d+)-s(\d+)$", "rows \\ start")
    assert out.splitlines()[1:5] == ["#### csa2: one median, p2l/one", "", "| rows \\ start | 0 | 32768 | largest p2l/one |",
                                     "|---|---|---|---|"]
    assert out.splitlines()[5:7] == ["| 4096 | 100 - | 32868 0.00 | 0.00 |", "| 8192 | 100 - | 32868 0.00 | 0.00 |"]
    assert out.splitlines()[-1] == "csa2 p2l/one: 2 points, verdicts {'lower': 2}, ratio of medians 0.002 .. 0.002"
    for args, why in ((["--value", "nope"], "is not a table"), (["--value", "one", "--split", "(a)(b)"], "three groups"),
                      (["--value", "one", "--metric", "us"], "one-metric compare")):
        try:
            rc.main(["pivot", str(cmp), *args])
        except SystemExit as exc:
            assert exc.code == 2
        else:
            raise AssertionError(args)
        assert why in capsys.readouterr().err
    try:
        rc.main(["pivot", str(pre), "--value", "one"])
    except SystemExit as exc:
        assert exc.code == 2 and "give --split" in capsys.readouterr().err
    else:
        raise AssertionError("a one-field key without --split")


def test_bound_prints_a_checkable_pass_line(capsys) -> None:
    """bound: one line per check and a last PASS / FAIL line; two pooled tables give the median of medians."""
    head = "id,attn_n,attn_median,attn_min,attn_max\n"
    rep1 = write("rep1.csv", head + "grid-78,30,64.0,63.0,65.0\nflat-88,30,65.0,64.5,66.0\nflat-78,30,66.0,65.0,67.0\n")
    rep2 = write("rep2.csv", head + "grid-78,30,64.4,63.2,65.1\nflat-88,30,65.4,64.9,66.2\nflat-78,30,65.8,65.1,66.5\n")
    rep3 = write("rep3.csv", head + "grid-78,30,64.2,63.1,65.0\nflat-88,30,65.2,64.7,66.1\nflat-78,30,66.2,65.3,66.9\n")
    pooled = f"{rep1}+{rep2}+{rep3}"
    assert rc.main(["bound", pooled, "--key", "id", "--metric", "attn",
                    "--check", "a:flat-88<=grid-78*1.02", "--check", "b:flat-78<=grid-78*1.02"]) == 1
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("check a pass: A=flat-88 65.2 [64.5, 66.2] B=grid-78 64.2 [63, 65.1] A/B=1.0156")
    assert out[1].startswith("check b fail: A=flat-78 66 [65, 67] B=grid-78 64.2")
    assert out[-1] == "bound FAIL: 1 of 2 checks failed"
    assert rc.main(["bound", str(rep1), "--key", "id", "--metric", "attn", "--check", "a:flat-88<=grid-78*1.02"]) == 0
    assert capsys.readouterr().out.splitlines()[-1] == "bound PASS"


def test_bound_refuses_unknown_groups_and_bad_checks() -> None:
    import pytest

    table = write("t.csv", "id,attn_n,attn_median,attn_min,attn_max\ng,1,1.0,1.0,1.0\n")
    for check in ("x:g<=h*1.02", "x:g<=g*0", "x:g<g*1.02", "g<=g*1.02"):
        with pytest.raises(SystemExit) as exc:
            rc.main(["bound", str(table), "--key", "id", "--metric", "attn", "--check", check])
        assert exc.value.code == 2
    with pytest.raises(ValueError, match="given twice"):
        rc.parse_bounds(["x:a<=b*1", "x:c<=d*1"])


def test_even_by_judges_a_ratio_by_its_own_spread_and_ratio_of_chains() -> None:
    """--even-by NAME=S: NAME 'even' when |NAME - 1| <= 2 x |S - 1| (OWN_EVEN_RULE), over --spread's mark; S here is
    a --ratio-of of the two runs' ratios, and a --ratio-of may name an earlier --ratio-of."""
    a1 = write("ea1.csv", "k,v\nx,10\nx,10\nx,10\ny,10\ny,10\ny,10\n")
    a2 = write("ea2.csv", "k,v\nx,10\nx,10\nx,10\ny,10\ny,10\ny,10\n")
    b1 = write("eb1.csv", "k,v\nx,9.0\nx,9.0\nx,9.0\ny,9.9\ny,9.9\ny,9.9\n")
    b2 = write("eb2.csv", "k,v\nx,9.1\nx,9.1\nx,9.1\ny,9.0\ny,9.0\ny,9.0\n")
    argv = ["compare", "--key", "k", "--metric", "v", "--pool", "--table", f"A1={a1}", "--table", f"A2={a2}",
            "--table", f"B1={b1}", "--table", f"B2={b2}", "--table", f"A={a1}+{a2}", "--table", f"B={b1}+{b2}",
            "--ratio", "A2/A1", "--ratio", "B1/A1", "--ratio", "B2/A2", "--ratio", "B/A",
            "--ratio-of", "own=B2/A2:B1/A1", "--ratio-of", "chain=own:B/A", "--spread", "spread=A2/A1",
            "--even-by", "B/A=own", "--ratio-digits", "3"]
    buf = io.StringIO()
    with redirect_stdout(buf):
        assert rc.main(argv + ["--format", "json"]) == 0
    x, y = json.loads(buf.getvalue())
    assert abs(x["ratios"]["own"]["ratio"] - 9.1 / 9.0) < 1e-12 and abs(y["ratios"]["own"]["ratio"] - 9.0 / 9.9) < 1e-12
    assert abs(x["ratios"]["B/A"]["ratio"] - 0.905) < 1e-12 and abs(y["ratios"]["B/A"]["ratio"] - 0.945) < 1e-12
    # x: |0.905 - 1| = 0.095 > 2 x 0.0111 apart; y: 0.055 <= 2 x 0.0909 even, though --spread (0) alone says apart
    assert x["ratios"]["B/A"]["even"] is False and y["ratios"]["B/A"]["even"] is True
    assert abs(y["ratios"]["B/A"]["own_spread"] - (1 - 9.0 / 9.9)) < 1e-12
    assert y["ratios"]["B1/A1"]["even"] is False  # the others keep --spread's mark
    assert abs(x["ratios"]["chain"]["ratio"] - (9.1 / 9.0) / 0.905) < 1e-12
    buf = io.StringIO()
    with redirect_stdout(buf):
        assert rc.main(argv) == 0
    lines = buf.getvalue().splitlines()
    assert lines[3].split(" | ")[10] == "0.945 lower even", lines[3]
    for bad in (["--even-by", "B/A=X/Y"], ["--even-by", "B/A=B/A"], ["--even-by", "B/A"],
                ["--even-by", "B/A=own", "--even-by", "B/A=chain"], ["--ratio-of", "c=nope:B/A"]):
        try:
            rc.main(argv + bad)
        except SystemExit:
            continue
        raise AssertionError(bad)


def test_ratio_of_and_spread_mark_even_and_apart() -> None:
    """--ratio-of: (A/B)/(C/D) with quotient bounds; --spread: the largest |r - 1| of the listed ratios, and every
    other ratio 'even' within twice it (EVEN_RULE), else 'apart'."""
    r1 = {"ratio": 0.9, "lo": 0.85, "hi": 0.95, "verdict": "lower"}
    r2 = {"ratio": 0.95, "lo": 0.9, "hi": 1.0, "verdict": "overlap"}
    got = rc.ratio_of(r1, r2)
    assert abs(got["ratio"] - 0.9 / 0.95) < 1e-12 and got["lo"] == 0.85 / 1.0 and got["hi"] == 0.95 / 0.9
    assert got["verdict"] == "overlap" and rc.ratio_of(r1, r1)["verdict"] == "overlap"
    assert rc.ratio_of({"ratio": 0.8, "lo": 0.79, "hi": 0.81}, {"ratio": 1, "lo": 0.99, "hi": 1.01})["verdict"] == "lower"
    # A1/A2 run-to-run (A twice), B/A1 a configuration against A, (B/A1)/(B/A2) a quotient
    a1 = write("a1.csv", "k,v\nx,10\nx,10.1\nx,9.9\ny,10\ny,10\ny,10\n")
    a2 = write("a2.csv", "k,v\nx,10.2\nx,10.3\nx,10.1\ny,10.1\ny,10.1\ny,10.1\n")
    b = write("b.csv", "k,v\nx,10.3\nx,10.4\nx,10.2\ny,9.0\ny,9.1\ny,8.9\n")
    argv = ["compare", "--key", "k", "--metric", "v", "--pool", "--table", f"A1={a1}", "--table", f"A2={a2}",
            "--table", f"B={b}", "--ratio", "A2/A1", "--ratio", "B/A1", "--ratio", "B/A2",
            "--ratio-of", "carry=B/A1:B/A2", "--spread", "spread=A2/A1", "--ratio-digits", "3"]
    buf = io.StringIO()
    with redirect_stdout(buf):
        assert rc.main(argv + ["--format", "json"]) == 0
    x, y = json.loads(buf.getvalue())
    assert abs(x["spread"]["spread"] - 0.02) < 1e-12 and abs(y["spread"]["spread"] - 0.01) < 1e-12
    assert "even" not in x["ratios"]["A2/A1"]  # the spread's own ratios are not marked
    assert x["ratios"]["B/A1"]["even"] is True and y["ratios"]["B/A1"]["even"] is False  # 0.03 <= 0.04; 0.10 > 0.02
    assert abs(x["ratios"]["carry"]["ratio"] - 10.2 / 10.0) < 1e-12 and x["ratios"]["carry"]["even"] is True
    buf = io.StringIO()
    with redirect_stdout(buf):
        assert rc.main(argv) == 0
    lines = buf.getvalue().splitlines()
    assert lines[0] == "| k | A1 med [min,max] | A2 med [min,max] | B med [min,max] | A2/A1 | B/A1 | B/A2 | carry | spread |"
    assert lines[3] == ("| y | 10.0 | 10.1 | 9.0 [8.9,9.1] | 1.010 higher | 0.900 lower apart | 0.891 lower apart "
                        "| 1.010 overlap even | 0.010 |")
    for bad in (["--ratio-of", "c=B/A1"], ["--ratio-of", "c=B/A1:X/Y"], ["--spread", "s=X/Y"],
                ["--ratio-of", "B/A1=B/A1:B/A2"]):
        try:
            rc.main(argv[:-6] + bad)
        except SystemExit:
            continue
        raise AssertionError(bad)
