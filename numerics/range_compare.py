#!/usr/bin/env python3
"""Summarize repeated measurements and compare configurations by median ratio and range overlap.

Two subcommands over keyed tables (CSV, a JSON list of objects, a JSON object holding such a
list under --rows-field, or JSON Lines, a .jsonl file of one object a line, such as several runs' one-line
JSON results concatenated; --rows-field does not apply to it). Without --rows-field a JSON object that holds no
list of objects is one row (ONE_ROW_RULE), such as vllm/amd-kernels/amd_kernels_bench.py --out of one case
(several cases write a list); an object that holds one is refused (name the list with --rows-field):

  summarize  group rows by --key (comma list; "" = all rows one group) and write
             <metric>_median/_min/_max/_n per group (a metric field holding a list of numbers, such
             as a run's samples, counts each element as one value); --product NAME=A*B (repeatable)
             adds a metric NAME, the per-row product of fields A and B (None, so not counted, when
             either is missing or not a number), summarized after the --metric columns;
             --list-sum NAME=LIST:VALUE[:FIELD~REGEX] (repeatable) adds a metric NAME, per row the
             sum of VALUE over the elements of the row's list LIST whose FIELD matches REGEX (None
             when none does), e.g. one kernel's device time among a case's profiled kernels;
             --drop-above VALUE drops every value of a --metric (not of a --product or --list-sum)
             above VALUE before it is summarized and writes <metric>_dropped, their count per group (e.g. samples of a kernel timing stalled
             seconds by a device-wide queue eviction, which no kernel of the case takes);
             --weighted-sum NAME=KEY_REGEX*COUNT (repeatable, terms of one NAME add up; one-column
             --key) appends a group NAME whose every metric is the sum of COUNT x the metric of the
             one group whose key KEY_REGEX matches (median of medians times counts, min of mins,
             max of maxes; n the smallest n), e.g. a step's calls of several cases
  compare    join labelled summary tables on --key; for each --ratio A/B print the ratio of
             medians, its conservative bounds [A_min/B_max, A_max/B_min] and a verdict:
             'higher' or 'lower' only when the [min,max] ranges are disjoint, else 'overlap'.
             --metric repeats: one table per metric in the given order, each under a
             "### <metric>" heading (JSON: an object keyed by metric); a single --metric prints
             the bare table (JSON: the row list). --consensus NAME=A/B,C/D appends a column NAME:
             'higher' or 'lower' when every listed ratio present in the row has that verdict,
             'no verdict' when any is 'overlap' or they differ, '-' when none is present.
             --ratio-of NAME=A/B:C/D (repeatable) appends a column NAME, the ratio of two --ratio columns
             (A/B)/(C/D) (e.g. a change's carry-over from one baseline to another), its conservative bounds the
             bounds' quotients [lo1/hi2, hi1/lo2] and 'higher'/'lower' only when they exclude 1, else 'overlap'.
             --spread NAME=A/B,C/D appends a column NAME, the largest |r - 1| over those --ratio columns (e.g. each
             configuration's second run against its first), and marks every other ratio and --ratio-of cell
             'even' when |r - 1| <= 2 x NAME, else 'apart' (EVEN_RULE: a difference within twice the run-to-run
             spread is not told apart from none). A --ratio-of may name an earlier --ratio-of (e.g. a carry-over
             factor's second run over its first). --even-by NAME=S (repeatable) judges the --ratio or --ratio-of
             column NAME by its own spread instead: 'even' when |NAME - 1| <= 2 x |S - 1|, S another such column
             (e.g. NAME's second run over its first; OWN_EVEN_RULE), overriding --spread's mark of NAME

  pivot      lay out compare --format json output as grids (pivot_tables): each row's key gives a (group, row,
             column) cell, the key's three fields or --split REGEX's three groups on the key's fields joined by
             ","; per group one Markdown table, rows and columns sorted (numerically when all are integers),
             each cell the --value table's median (--value-digits, default 0) then each ratio of medians
             (--ratio-digits, default 2) with '!' when its verdict is 'higher', a cell '' when the grid lacks the
             point and '-' for a missing value or ratio; a last column each ratio's largest over the row; then
             per group and ratio the points, the count of each verdict and the smallest and largest ratio.
             --metric picks a metric of a several-metric compare; --axes TEXT heads the row labels (default
             'row \\ column'), --value-name TEXT names the cell value in each group's heading (default
             '<value> median'). For example, a route sweep's `decode` and `prefill` grids are
             --value one --axes 'requests \\ context' --value-name 'one-level us' and the same with
             --split 'prefill-(.*)-r(\\d+)-s(\\d+)$' --axes 'rows \\ start':
             range_compare.py pivot decode-grid.json --value one --axes 'requests \\ context' --value-name 'one-level us'

  bound      a pass line a script can check: per --check NAME:A<=B*FACTOR, whether the median of group A of a
             summary table (summarize's output; TABLE+TABLE pools several, e.g. one per repetition: median of medians)
             is at most FACTOR times group B's, for one --metric; one line per check
             ("check NAME pass|fail: A=<median> B=<median> A/B=<ratio> limit=<FACTOR>", the [min, max] of each after
             it), then "bound PASS" (exit 0) or "bound FAIL: K of N checks failed" (exit 1); a check whose group is
             missing or has no value is an error (exit 2). E.g. a kernel variant at 88 rows against the default
             kernel at 78, within 2 %:
             range_compare.py bound rep1.csv+rep2.csv --key id --metric attn \\
                 --check 'flat88:flat-g107-l088<=grid-g107-l078*1.02'

  fit        per group of a summary table's rows, the least-squares line <metric>_median = intercept + slope x
             (fit_line), x a number read from a field: --x FIELD~REGEX (the regex's first group, e.g. a chunk's
             start position from a case id) and the group the regex --group FIELD~REGEX's first group (rows with
             the same group are one line; default every row one group); per group n, intercept, slope, r2,
             the largest |residual| and, for each --predict X, the line's value at X; a row whose x or metric
             is not a number is left out. E.g. a per-call cost against the position of a prefill chunk:
             range_compare.py fit summary.csv --metric qtile --x 'id~-s(\\d+)$' --group 'id~/(.*)-s\\d+$'
                 --predict 121934

Per-repetition tables (load_reps: one row per repetition, {key: {repetition index: value}}) give an
interval of a ratio of medians: bootstrap_ratio (percentile bootstrap, each side resampled on its own)
or bootstrap_ratio_paired (repetition indices drawn jointly), both refusing fewer than MIN_REPETITIONS
(5) values a side or a 0 in the denominator; interval_verdict reads it as 'higher', 'lower' or
'no verdict', combine_flags turns a verdict and flags into a run word ('flagged', 'incomplete' or the
verdict) and final_word applies a re-run to a flagged first run. tokenspeed/serving/decide.py is the
serving comparison built from them.

A metric without _median/_min/_max columns is read as a single value (min = median = max).
Metric names may be dotted paths into nested JSON objects (summary.Req Throughput (req/s)).
Standard library only.

  range_compare.py summarize --key batch_size --metric output_tok_s stages.json --rows-field stages
  range_compare.py summarize --key c --metric summary.TPOT --rows-field results benchmark.json \\
      --product "out=summary.Req Throughput (req/s)*summary.Avg Output Tokens"
  range_compare.py compare --key L,B --metric system_tok_s \\
      --table EP4=ep4/summary.csv --table TP4=tp4/summary.csv --ratio EP4/TP4 [--scale EP8=0.5]
  range_compare.py summarize base.json --rows-field cases --key id --metric result.samples_us \\
      --list-sum "attn=profile.kernels:device_time_us.p50:name~^gluon_dsv41_selected_attention" \\
      --weighted-sum 'step=rope_0$*2' --weighted-sum 'step=rope_2$*18' --weighted-sum 'step=rope_1$*20'
      (a tokenspeed_kernel.benchmark.ci result: per case its samples and one kernel's Proton p50,
      and a decode step's 40 calls; compare two such summaries with --ratio head/base)

LABEL=A.csv+B.csv pools two summaries of the same points (median of medians, outer min/max); a
table with two rows for one key is refused unless --pool pools them the same way. --alias
batch_size=B and --where L=50000 join tables whose key columns differ; --key-divide EP8=B/8 with
--scale EP8=0.125 compares per-rank batch and per-GPU throughput across rank counts.

--where NAME=VALUE (equal as text) or NAME~REGEX (re.search) is the same filter in both
subcommands and in load_reps: it applies to rows that have the field, and rows without it are
kept, so one filter can serve tables with different columns.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import statistics
import sys
from pathlib import Path


ONE_ROW_RULE = ("without --rows-field a JSON object that holds no list of objects is one row (a one-case result, "
                "e.g. amd_kernels_bench.py --out of one case); one that holds a list of objects is refused")


def read_rows(path: str | Path, rows_field: str | None = None) -> list[dict]:
    path = Path(path)
    if path.suffix == ".csv":
        with path.open(newline="") as fh:
            return list(csv.DictReader(fh))
    if path.suffix == ".jsonl":  # one JSON object a line (e.g. several runs' one-object results, concatenated)
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if rows_field:
            raise ValueError(f"{path}: --rows-field does not apply to JSON lines")
        return rows
    data = json.loads(path.read_text())
    if rows_field:
        for part in rows_field.split("."):
            data = data[part]
    elif isinstance(data, dict) and not any(isinstance(v, list) and v and all(isinstance(e, dict) for e in v)
                                            for v in data.values()):
        return [data]  # ONE_ROW_RULE
    if isinstance(data, dict):
        raise ValueError(f"{path}: JSON object{f' at --rows-field {rows_field}' if rows_field else ' holding a list of objects'}"
                         "; name the list with --rows-field")
    return list(data)


def field(row: dict, name: str):
    """Field `name` of `row`: a key of the row, or a dotted path into nested objects.

    A path is split at every dot first (`summary.rps`); when that does not resolve, a key that itself
    holds dots is tried, the longest key the remaining path starts with at each level first, so
    `summary.Spec. Accept Rate` reaches EvalScope's `Spec. Accept Rate` inside `summary`.
    """
    if name in row:
        return row[name]
    value = row
    for part in name.split("."):
        if not isinstance(value, dict) or part not in value:
            return dotted_key_field(row, name)
        value = value[part]
    return value


def dotted_key_field(value, path: str):
    """`path` under `value`, matching keys that contain dots (longest first); None when absent."""
    if not isinstance(value, dict):
        return None
    if path in value:
        return value[path]
    for key in sorted((k for k in value if isinstance(k, str) and path.startswith(k + ".")), key=len, reverse=True):
        found = dotted_key_field(value[key], path[len(key) + 1:])
        if found is not None:
            return found
    return None


def number(value) -> float | None:
    if value in (None, "", "None", "nan"):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return None if out != out else out


def key_of(row: dict, key: list[str]) -> tuple:
    out = []
    for k in key:
        v = field(row, k)
        n = number(v)
        out.append(int(n) if n is not None and n == int(n) else (n if n is not None else v))
    return tuple(out)


def parse_products(specs: list[str], taken=()) -> list[tuple[str, str, str]]:
    """Parse --product NAME=A*B into (NAME, A, B); a NAME in taken (the --key and --metric names) or
    given twice is refused."""
    out = []
    for spec in specs:
        name, sep, expr = spec.partition("=")
        a, star, b = expr.partition("*")
        if not sep or not star or not name or not a or not b:
            raise ValueError(f"--product {spec!r}: expected NAME=A*B")
        out.append((name, a, b))
    taken = set(taken)
    for name, a, b in out:
        if name in taken:
            raise ValueError(f"--product {name}={a}*{b}: {name!r} is already a --key, --metric or --product name")
        taken.add(name)
    return out


def add_products(rows: list[dict], products: list[tuple[str, str, str]]) -> list[dict]:
    """Copy each row with every product metric set.

    The product is None (left out of _n) when a factor is missing or not a number. A product name
    that is already a field of a row is refused (ValueError) rather than overwriting it."""
    if not products:
        return rows
    out = []
    for row in rows:
        row = dict(row)
        for name, a, b in products:
            if field(row, name) is not None:
                raise ValueError(f"--product {name}={a}*{b}: the input already has a field {name!r}")
            x, y = number(field(row, a)), number(field(row, b))
            row[name] = None if x is None or y is None else x * y
        out.append(row)
    return out


def parse_list_sums(specs: list[str], taken=()) -> list[tuple[str, str, str, str | None, str | None]]:
    """Parse --list-sum NAME=LIST:VALUE[:FIELD~REGEX] into (NAME, LIST, VALUE, FIELD, REGEX); a NAME in taken (the
    --key, --metric and --product names) or given twice is refused, as is a bad regular expression."""
    out, taken = [], set(taken)
    for spec in specs:
        name, sep, expr = spec.partition("=")
        parts = expr.split(":", 2)
        if not sep or not name or len(parts) < 2 or not parts[0] or not parts[1]:
            raise ValueError(f"--list-sum {spec!r}: expected NAME=LIST:VALUE[:FIELD~REGEX]")
        fld = rx = None
        if len(parts) == 3:
            fld, tilde, rx = parts[2].partition("~")
            if not tilde or not fld:
                raise ValueError(f"--list-sum {spec!r}: the filter is FIELD~REGEX")
            try:
                re.compile(rx)
            except re.error as exc:
                raise ValueError(f"--list-sum {spec!r}: bad regular expression: {exc}") from None
        if name in taken:
            raise ValueError(f"--list-sum {spec!r}: {name!r} is already a --key, --metric, --product or --list-sum name")
        taken.add(name)
        out.append((name, parts[0], parts[1], fld, rx))
    return out


def add_list_sums(rows: list[dict], sums: list[tuple[str, str, str, str | None, str | None]]) -> list[dict]:
    """Copy each row with every --list-sum metric set: the sum of VALUE over the elements of the row's LIST whose
    FIELD matches REGEX (every element without a filter); None (not counted) when the row has no such list or no
    element matches with a number. A name that is already a field of a row is refused (ValueError)."""
    if not sums:
        return rows
    out = []
    for row in rows:
        row = dict(row)
        for name, lst, value, fld, rx in sums:
            if field(row, name) is not None:
                raise ValueError(f"--list-sum {name}: the input already has a field {name!r}")
            items = field(row, lst)
            vals = [] if not isinstance(items, list) else [
                v for v in (number(field(e, value)) for e in items
                            if isinstance(e, dict) and (rx is None or re.search(rx, str(field(e, fld)))))
                if v is not None]
            row[name] = sum(vals) if vals else None
        out.append(row)
    return out


def values(row: dict, metric: str) -> list[float]:
    """The numbers of a metric in a row: its value, or each number of a list it holds (a run's samples)."""
    v = field(row, metric)
    if isinstance(v, list):
        return [x for x in (number(e) for e in v) if x is not None]
    n = number(v)
    return [] if n is None else [n]


def parse_weighted(specs: list[str]) -> dict[str, list[tuple[str, float]]]:
    """Parse --weighted-sum NAME=KEY_REGEX*COUNT (repeatable) into {NAME: [(KEY_REGEX, COUNT), ...]}, in order."""
    out: dict[str, list[tuple[str, float]]] = {}
    for spec in specs:
        name, sep, expr = spec.partition("=")
        rx, star, count = expr.rpartition("*")
        c = number(count)
        if not sep or not name or not star or not rx or c is None:
            raise ValueError(f"--weighted-sum {spec!r}: expected NAME=KEY_REGEX*COUNT")
        try:
            re.compile(rx)
        except re.error as exc:
            raise ValueError(f"--weighted-sum {spec!r}: bad regular expression: {exc}") from None
        out.setdefault(name, []).append((rx, c))
    return out


def weighted_rows(summary: list[dict], key: list[str], metrics: list[str],
                  weighted: dict[str, list[tuple[str, float]]]) -> list[dict]:
    """One summary row per --weighted-sum NAME: per metric the sum of COUNT x the median (min, max) of the one group
    whose key matches each KEY_REGEX, n the smallest n of its terms; None when a term has no value. Refuses a key of
    several columns, a NAME that is already a group, and a KEY_REGEX matching no group or several."""
    if not weighted:
        return []
    if len(key) != 1:
        raise ValueError("--weighted-sum needs a one-column --key")
    names = {str(r[key[0]]): r for r in summary}
    out = []
    for name, terms in weighted.items():
        if name in names:
            raise ValueError(f"--weighted-sum {name}: a group of that key already exists")
        rows = []
        for rx, c in terms:
            hits = [k for k in names if re.search(rx, k)]
            if len(hits) != 1:
                raise ValueError(f"--weighted-sum {name}={rx}*{c:g}: {len(hits)} groups match, need 1: {hits[:5]}")
            rows.append((names[hits[0]], c))
        rec = {key[0]: name}
        for m in metrics:
            if all(f"{m}_dropped" in r for r, _ in rows):  # --drop-above: the terms' dropped values, not weighted
                rec[f"{m}_dropped"] = sum(r[f"{m}_dropped"] for r, _ in rows)
            ns = [r[f"{m}_n"] for r, _ in rows]
            rec[f"{m}_n"] = min(ns)
            for q in ("median", "min", "max"):
                vs = [r[f"{m}_{q}"] for r, _ in rows]
                rec[f"{m}_{q}"] = None if any(v is None for v in vs) else sum(c * v for (_, c), v in zip(rows, vs))
        out.append(rec)
    return out


def summarize(rows: list[dict], key: list[str], metrics: list[str], drop_above: float | None = None,
              drop_metrics: list[str] | None = None) -> list[dict]:
    """Per group of ``key``: each metric's n, median, min and max; with ``drop_above``, the values above it of each
    metric in ``drop_metrics`` (default: every metric) are left out and counted in <metric>_dropped."""
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        groups.setdefault(key_of(row, key), []).append(row)
    out = []
    for k in sorted(groups, key=lambda t: tuple((0, x) if isinstance(x, (int, float)) else (1, str(x)) for x in t)):
        rec = dict(zip(key, k))
        for m in metrics:
            vals = [v for r in groups[k] for v in values(r, m)]
            if drop_above is not None and (drop_metrics is None or m in drop_metrics):
                kept = [v for v in vals if v <= drop_above]
                rec[f"{m}_dropped"] = len(vals) - len(kept)
                vals = kept
            rec[f"{m}_n"] = len(vals)
            rec[f"{m}_median"] = statistics.median(vals) if vals else None
            rec[f"{m}_min"] = min(vals) if vals else None
            rec[f"{m}_max"] = max(vals) if vals else None
        out.append(rec)
    return out


def stat(row: dict, metric: str, scale: float = 1.0) -> tuple[float, float, float] | None:
    med = number(field(row, metric + "_median"))
    if med is None:
        single = number(field(row, metric))
        if single is None:
            return None
        return single * scale, single * scale, single * scale
    lo = number(field(row, metric + "_min"))
    hi = number(field(row, metric + "_max"))
    lo = med if lo is None else lo
    hi = med if hi is None else hi
    return med * scale, lo * scale, hi * scale


def compare(a: tuple[float, float, float], b: tuple[float, float, float]) -> dict:
    """Ratio of medians a/b with conservative bounds and a disjoint-range verdict."""
    verdict = "higher" if a[1] > b[2] else "lower" if a[2] < b[1] else "overlap"
    return {"ratio": a[0] / b[0], "lo": a[1] / b[2] if b[2] else None,
            "hi": a[2] / b[1] if b[1] else None, "verdict": verdict}


def consensus(results: list[dict | None]) -> dict:
    """One verdict over several compare() results of a row: the common 'higher'/'lower', else 'no verdict'.

    A missing result (None: a table lacks the row's key) is left out; one 'overlap', or 'higher'
    beside 'lower', gives 'no verdict'; with no result present the verdict is None. n counts the
    results present."""
    present = [c["verdict"] for c in results if c]
    if not present:
        return {"verdict": None, "n": 0}
    first = present[0]
    agree = first in ("higher", "lower") and all(v == first for v in present)
    return {"verdict": first if agree else "no verdict", "n": len(present)}


def ratio_of(r1: dict, r2: dict) -> dict:
    """(A/B)/(C/D) of two compare() results: the quotient of the ratios, conservative bounds [lo1/hi2, hi1/lo2]
    (None when a bound is missing or 0) and 'higher'/'lower' only when the bounds exclude 1, else 'overlap'."""
    lo = r1["lo"] / r2["hi"] if r1["lo"] is not None and r2["hi"] else None
    hi = r1["hi"] / r2["lo"] if r1["hi"] is not None and r2["lo"] else None
    verdict = ("higher" if lo is not None and lo > 1 else "lower" if hi is not None and hi < 1 else "overlap")
    return {"ratio": r1["ratio"] / r2["ratio"], "lo": lo, "hi": hi, "verdict": verdict}


EVEN_RULE = ("a ratio r is 'even' when |r - 1| <= 2 x the spread (the largest |s - 1| over the --spread ratios of "
             "its row, e.g. each configuration's second run against its first), else 'apart'")


OWN_EVEN_RULE = ("--even-by NAME=S: the ratio NAME is 'even' when |NAME - 1| <= 2 x |S - 1|, S its own spread (e.g. "
                 "NAME's second run over its first), else 'apart'")


def even_by_marks(ratios: dict[str, dict | None], even_by: dict[str, str]) -> None:
    """--even-by: each named ratio present with its spread column gets "even" (OWN_EVEN_RULE) and "own_spread"
    (|S - 1|) in place, overriding --spread's mark; a ratio whose spread column is missing loses any mark."""
    for name, by in even_by.items():
        c, s = ratios.get(name), ratios.get(by)
        if not c:
            continue
        if not s:
            c.pop("even", None)
            continue
        c["own_spread"] = abs(s["ratio"] - 1)
        c["even"] = abs(c["ratio"] - 1) <= 2 * c["own_spread"]


def spread_marks(ratios: dict[str, dict | None], names: list[str]) -> float | None:
    """--spread: the largest |r - 1| over the ratios named (None when none is present); every other present ratio
    gets "even" (EVEN_RULE) in place."""
    present = [ratios[q]["ratio"] for q in names if ratios.get(q)]
    if not present:
        return None
    s = max(abs(r - 1) for r in present)
    for q, c in ratios.items():
        if c and q not in names:
            c["even"] = abs(c["ratio"] - 1) <= 2 * s
    return s


def compare_tables(tables: dict[str, dict[tuple, dict]], metric: str, ratios: list[tuple[str, str]],
                   scales: dict[str, float] | None = None,
                   groups: dict[str, list[str]] | None = None,
                   ratios_of: dict[str, tuple[str, str]] | None = None,
                   spread: tuple[str, list[str]] | None = None,
                   even_by: dict[str, str] | None = None) -> list[dict]:
    """Rows of values and ratios per key; groups ({name: ["A/B", ...]}) adds rec["consensus"][name]; ratios_of
    ({name: ("A/B", "C/D")}, in order: a later one may name an earlier) adds rec["ratios"][name] = ratio_of(...);
    spread ((name, ["A/B", ...])) adds rec["spread"] = {name: value} and each other ratio's "even" (spread_marks);
    even_by ({name: spread column}) re-marks those ratios by their own spread (even_by_marks)."""
    scales = scales or {}
    keys = sorted({k for t in tables.values() for k in t},
                  key=lambda t: tuple((0, x) if isinstance(x, (int, float)) else (1, str(x)) for x in t))
    out = []
    for k in keys:
        rec = {"key": k, "values": {}, "ratios": {}}
        for label, table in tables.items():
            row = table.get(k)
            rec["values"][label] = stat(row, metric, scales.get(label, 1.0)) if row else None
        for a, b in ratios:
            va, vb = rec["values"].get(a), rec["values"].get(b)
            rec["ratios"][f"{a}/{b}"] = compare(va, vb) if va and vb else None
        for name, (q1, q2) in (ratios_of or {}).items():
            r1, r2 = rec["ratios"].get(q1), rec["ratios"].get(q2)
            rec["ratios"][name] = ratio_of(r1, r2) if r1 and r2 else None
        if spread:
            rec["spread"] = {spread[0]: spread_marks(rec["ratios"], spread[1])}
        if even_by:
            even_by_marks(rec["ratios"], even_by)
        if groups:
            rec["consensus"] = {name: consensus([rec["ratios"][q] for q in names]) for name, names in groups.items()}
        out.append(rec)
    return out


def fmt_value(v, digits: int) -> str:
    if not v:
        return "-"
    med, lo, hi = v
    return f"{med:.{digits}f}" if lo == hi == med else f"{med:.{digits}f} [{lo:.{digits}f},{hi:.{digits}f}]"


def fmt_ratio(c, digits: int, bounds: bool) -> str:
    if not c:
        return "-"
    text = f"{c['ratio']:.{digits}f}"
    if bounds and c["lo"] is not None and c["hi"] is not None:
        text += f" [{c['lo']:.{digits}f},{c['hi']:.{digits}f}]"
    return f"{text} {c['verdict']}" + ("" if "even" not in c else " even" if c["even"] else " apart")


def markdown(rows: list[dict], key: list[str], labels: list[str], ratios: list[str], digits: int,
             ratio_digits: int, bounds: bool, groups: list[str] = (), spread: str | None = None) -> str:
    head = key + [f"{l} med [min,max]" for l in labels] + ratios + list(groups) + ([spread] if spread else [])
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        cells = [str(x) for x in r["key"]]
        cells += [fmt_value(r["values"][l], digits) for l in labels]
        cells += [fmt_ratio(r["ratios"][q], ratio_digits, bounds) for q in ratios]
        cells += [r["consensus"][g]["verdict"] or "-" for g in groups]
        if spread:
            s = r["spread"][spread]
            cells.append("-" if s is None else f"{s:.{ratio_digits}f}")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def pool(rows: list[dict], metric: str) -> dict:
    """One row from several summaries of the same point: median of medians, min of mins, max of maxes."""
    stats = [s for s in (stat(r, metric) for r in rows) if s]
    if not stats:
        return {}
    return {metric + "_median": statistics.median(s[0] for s in stats),
            metric + "_min": min(s[1] for s in stats), metric + "_max": max(s[2] for s in stats)}


def parse_where(conditions: list[str]) -> list[tuple[str, str, str]]:
    """NAME=VALUE or NAME~REGEX -> (name, op, value); raises ValueError on anything else."""
    out = []
    for cond in conditions:
        m = re.fullmatch(r"([^=~]+)([=~])(.*)", cond)
        if not m:
            raise ValueError(f"--where {cond!r}: expected NAME=VALUE or NAME~REGEX")
        name, op, value = m.groups()
        if op == "~":
            try:
                re.compile(value)
            except re.error as exc:
                raise ValueError(f"--where {cond!r}: bad regular expression: {exc}") from None
        out.append((name, op, value))
    return out


def keep(row: dict, where: list[tuple[str, str, str]]) -> bool:
    """True unless the row has a filtered field whose value does not match."""
    for name, op, value in where:
        v = field(row, name)
        if v is None:
            continue
        if (str(v) != value) if op == "=" else not re.search(value, str(v)):
            return False
    return True


def load_table(spec: str, key: list[str], rows_field: str | None, metric: str | None = None,
               aliases: dict[str, str] | None = None, where: list[tuple[str, str, str]] | None = None,
               pool_duplicates: bool = False) -> tuple[str, dict[tuple, dict]]:
    """LABEL=PATH, or LABEL=PATH+PATH to pool several summaries of the same points (needs metric).

    aliases maps a source column to a key column (batch_size=B); where is parse_where's output.
    Two rows with one key are pooled with "+" or pool_duplicates, otherwise refused."""
    label, sep, paths = spec.partition("=")
    if not sep or not label or not paths:
        raise ValueError(f"--table {spec!r}: expected LABEL=PATH")
    groups: dict[tuple, list[dict]] = {}
    for path in paths.split("+"):
        for row in read_rows(path, rows_field):
            row = dict(row)
            for src, dst in (aliases or {}).items():
                if src in row and dst not in row:
                    row[dst] = row[src]
            if keep(row, where or []):
                groups.setdefault(key_of(row, key), []).append(row)
    if "+" not in paths and not pool_duplicates:
        dup = [k for k, v in groups.items() if len(v) > 1]
        if dup:
            raise ValueError(f"{label}: {len(dup)} keys have several rows (first {dup[0]}); narrow with --where "
                             "or --key, or pool them with --pool")
        return label, {k: v[0] for k, v in groups.items()}
    if not metric:
        raise ValueError("pooling tables needs the metric")
    return label, {k: pool(v, metric) for k, v in groups.items()}


def parse_bounds(specs: list[str]) -> list[tuple[str, str, str, float]]:
    """Parse --check NAME:A<=B*FACTOR (repeatable) into (name, a, b, factor); names must be distinct."""
    out = []
    for spec in specs:
        m = re.fullmatch(r"([^:]+):(.+?)<=(.+)\*([0-9.eE+-]+)", spec)
        factor = number(m.group(4)) if m else None
        if not m or factor is None or factor <= 0:
            raise ValueError(f"--check {spec!r}: expected NAME:A<=B*FACTOR with FACTOR > 0")
        if m.group(1) in {c[0] for c in out}:
            raise ValueError(f"--check {spec!r}: name {m.group(1)!r} given twice")
        out.append((m.group(1), m.group(2), m.group(3), factor))
    return out


def bound_checks(table: dict[tuple, dict], metric: str, checks: list[tuple[str, str, str, float]]) -> list[dict]:
    """Each check's verdict: pass when A's median is at most FACTOR x B's (a one-column key: the group names).
    Refuses a group the table lacks or without a value of the metric."""
    groups = {str(k[0]): r for k, r in table.items()}
    out = []
    for name, a, b, factor in checks:
        stats = []
        for g in (a, b):
            if g not in groups:
                raise ValueError(f"--check {name}: no group {g!r} in the table")
            st = stat(groups[g], metric)
            if st is None:
                raise ValueError(f"--check {name}: group {g!r} has no {metric} value")
            stats.append(st)
        (am, amin, amax), (bm, bmin, bmax) = stats
        out.append({"check": name, "a": a, "b": b, "a_median": am, "a_min": amin, "a_max": amax, "b_median": bm,
                    "b_min": bmin, "b_max": bmax, "ratio": am / bm if bm else None, "limit": factor,
                    "pass": am <= factor * bm})
    return out


def write_rows(rows: list[dict], fmt: str, out) -> None:
    if fmt == "json":
        json.dump(rows, out, indent=1)
        out.write("\n")
        return
    names: list[str] = []
    for r in rows:
        names += [k for k in r if k not in names]
    w = csv.DictWriter(out, fieldnames=names)
    w.writeheader()
    w.writerows(rows)


def write_compare(results: dict[str, tuple[list[str], list[dict]]], key: list[str], ratios: list[str], fmt: str,
                  digits: int, ratio_digits: int, bounds: bool, out, groups: list[str] = (),
                  spread: str | None = None) -> None:
    """Write compare_tables results per metric ({metric: (labels, rows)}, in order).

    One metric: the bare table (Markdown) or row list (JSON). Several: in Markdown one table per
    metric under a "### <metric>" heading, in JSON one object keyed by metric name."""
    def rows_json(rows: list[dict]) -> list[dict]:
        return [{**r, "key": list(r["key"])} for r in rows]

    if fmt == "json":
        if len(results) == 1:
            (_, rows), = results.values()
            json.dump(rows_json(rows), out, indent=1)
        else:
            json.dump({m: rows_json(rows) for m, (_, rows) in results.items()}, out, indent=1)
        out.write("\n")
        return
    if len(results) == 1:
        (labels, rows), = results.values()
        out.write(markdown(rows, key, labels, ratios, digits, ratio_digits, bounds, groups, spread))
        return
    out.write("\n".join(f"### {m}\n\n" + markdown(rows, key, labels, ratios, digits, ratio_digits, bounds, groups,
                                                     spread)
                         for m, (labels, rows) in results.items()))


# ---------------------------------------------------------------- pivot: compare rows as grids

def _sorted_axis(values) -> list:
    """An axis's labels, as integers in numeric order when every label is one, else as text in text order."""
    vals = list(dict.fromkeys(values))
    try:
        return sorted(vals, key=lambda v: int(str(v)))
    except ValueError:
        return sorted(vals, key=str)


def pivot_tables(rows: list[dict], value: str, split: str | None = None, axes: str = "row \\ column",
                 value_name: str | None = None, value_digits: int = 0, ratio_digits: int = 2) -> str:
    """Markdown grids of compare_tables rows (compare --format json): see the pivot subcommand."""
    if not rows:
        raise ValueError("pivot: no compare rows")
    ratios = list(rows[0].get("ratios") or {})
    rx = re.compile(split) if split else None
    if rx is not None and rx.groups != 3:
        raise ValueError(f"--split {split!r}: the regex needs three groups (group, row, column)")
    cells: dict[tuple, dict] = {}
    for r in rows:
        key = list(r["key"])
        if rx is not None:
            m = rx.search(",".join(str(k) for k in key))
            if not m:
                raise ValueError(f"--split {split!r} does not match key {key!r}")
            coord = m.groups()
        elif len(key) == 3:
            coord = tuple(str(k) for k in key)
        else:
            raise ValueError(f"key {key!r} has {len(key)} fields: give --split REGEX with three groups")
        if value not in (r.get("values") or {}):
            raise ValueError(f"--value {value!r} is not a table of the compare (labels {sorted(r.get('values') or {})})")
        if coord in cells:
            raise ValueError(f"two compare rows give the cell {coord!r}")
        cells[coord] = r
    name = value_name or f"{value} median"
    out = []
    for group in sorted({c[0] for c in cells}):
        mine = {c: r for c, r in cells.items() if c[0] == group}
        a_vals = _sorted_axis(c[1] for c in mine)
        b_vals = _sorted_axis(c[2] for c in mine)
        out += ["", f"#### {group}: {name}, " + ", ".join(ratios), ""]
        out.append(f"| {axes} | " + " | ".join(str(b) for b in b_vals) + " | largest " + ", ".join(ratios) + " |")
        out.append("|---" * (len(b_vals) + 2) + "|")
        for a in a_vals:
            row_cells, present = [], []
            for b in b_vals:
                r = mine.get((group, a, b))
                if r is None:
                    row_cells.append("")
                    continue
                present.append(r)
                v = r["values"].get(value)
                txt = f"{v[0]:.{value_digits}f}" if v else "-"
                for q in ratios:
                    c = r["ratios"].get(q)
                    txt += " -" if not c else f" {c['ratio']:.{ratio_digits}f}" + ("!" if c["verdict"] == "higher" else "")
                row_cells.append(txt)
            top = []
            for q in ratios:
                got = [r["ratios"][q]["ratio"] for r in present if r["ratios"].get(q)]
                top.append(f"{max(got):.{ratio_digits}f}" if got else "-")
            out.append(f"| {a} | " + " | ".join(row_cells) + f" | {' '.join(top)} |")
        for q in ratios:
            rs = [r["ratios"][q] for r in mine.values() if r["ratios"].get(q)]
            if not rs:
                out += ["", f"{group} {q}: 0 points"]
                continue
            cnt: dict[str, int] = {}
            for c in rs:
                cnt[c["verdict"]] = cnt.get(c["verdict"], 0) + 1
            out += ["", f"{group} {q}: {len(rs)} points, verdicts {dict(sorted(cnt.items()))}, ratio of medians "
                        f"{min(c['ratio'] for c in rs):.3f} .. {max(c['ratio'] for c in rs):.3f}"]
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------- fit: a line through a summary's medians

def fit_line(xs: list[float], ys: list[float]) -> dict:
    """Least squares y = intercept + slope x: n, intercept, slope, r2 (1 when y is constant, so fitted exactly) and
    the largest |residual|; ValueError with fewer than two distinct x."""
    n = len(xs)
    if n != len(ys) or n < 2 or len(set(xs)) < 2:
        raise ValueError("fit needs at least two distinct x")
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    syy = sum((y - my) ** 2 for y in ys)
    slope = sxy / sxx
    intercept = my - slope * mx
    resid = [y - intercept - slope * x for x, y in zip(xs, ys)]
    ss = sum(r * r for r in resid)
    return {"n": n, "intercept": intercept, "slope": slope, "r2": 1.0 - ss / syy if syy else 1.0,
            "max_abs_residual": max(abs(r) for r in resid)}


def fit_plane(points) -> tuple[float, float, float] | None:
    """Least squares y = a + b x1 + c x2 over points (x1, x2, y) by Gauss-Jordan elimination of the normal equations
    with partial pivoting: (a, b, c), or None with fewer than 4 points or a singular system. The importable fit of
    kernel_components.py's dp_padding and petit_layer.py --stage-balance."""
    n = len(points)
    if n < 4:
        return None
    m = [[0.0] * 4 for _ in range(3)]
    for x1, x2, y in points:
        v = (1.0, x1, x2)
        for i in range(3):
            for j in range(3):
                m[i][j] += v[i] * v[j]
            m[i][3] += v[i] * y
    for c in range(3):
        p = max(range(c, 3), key=lambda r: abs(m[r][c]))
        if abs(m[p][c]) < 1e-12:
            return None
        m[c], m[p] = m[p], m[c]
        for r in range(3):
            if r != c:
                f = m[r][c] / m[c][c]
                m[r] = [a - f * b for a, b in zip(m[r], m[c])]
    return tuple(m[i][3] / m[i][i] for i in range(3))


def fit_groups(rows: list[dict], metric: str, x_spec: tuple[str, str], group_spec: tuple[str, str] | None,
               predict: list[float]) -> list[dict]:
    """fit: one line a group (module docstring)."""
    col = metric + "_median" if any(metric + "_median" in r for r in rows) else metric
    xf, xr = x_spec[0], re.compile(x_spec[1])
    pts: dict[str, list[tuple[float, float]]] = {}
    for row in rows:
        m = xr.search(str(field(row, xf)))
        y = number(field(row, col))
        if not m or y is None or number(m.group(1)) is None:
            continue
        g = ""
        if group_spec:
            gm = re.search(group_spec[1], str(field(row, group_spec[0])))
            if not gm:
                continue
            g = gm.group(1)
        pts.setdefault(g, []).append((number(m.group(1)), y))
    out = []
    for g in sorted(pts):
        xs, ys = zip(*sorted(pts[g]))
        try:
            line = fit_line(list(xs), list(ys))
        except ValueError as exc:
            raise ValueError(f"fit group {g!r}: {exc} (x {sorted(set(xs))})") from None
        rec = {"group": g, "metric": col, "x": ",".join(f"{x:g}" for x in xs), **line}
        for x in predict:
            rec[f"at_{x:g}"] = rec["intercept"] + rec["slope"] * x
        out.append(rec)
    return out


# ---------------------------------------------------------------- intervals of a ratio of medians over repetitions

def percentile(values: list[float], q: float) -> float | None:
    """Linear-interpolation percentile (q in [0, 1]) of values in any order (numpy's default method); None when
    there are none. The one percentile of the toolkit's statistics tools."""
    if not values:
        return None
    vals = sorted(values)
    pos = q * (len(vals) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(vals) - 1)
    return vals[lo] + (vals[hi] - vals[lo]) * (pos - lo)


# Fewest repetitions per side that decide bootstraps. The percentile bootstrap of a median only has the
# side's own values to draw from: at n = 1 the interval is the point median(a)/median(b), and at n = 3 its
# lower bound is min(a)/max(b) (both resampled medians take their extreme with probability 7/27 > 2.5 %).
MIN_REPETITIONS = 5


def check_ratio_inputs(a: list[float], b: list[float], min_n: int) -> None:
    """Raise ValueError when a side has fewer than min_n values or b holds a 0 (a ratio's denominator)."""
    if len(a) < min_n or len(b) < min_n:
        raise ValueError(f"n = {len(a)}/{len(b)} repetitions, below the minimum {min_n} per side")
    if any(v == 0 for v in b):
        raise ValueError("the reference side holds a 0 value (the ratio's denominator)")


def bootstrap_ratio(a: list[float], b: list[float], resamples: int = 10000, seed: int = 0,
                    level: float = 0.95, min_n: int = MIN_REPETITIONS) -> tuple[float, float]:
    """Percentile bootstrap interval of median(a)/median(b), each side resampled with replacement on its own.

    One random.Random(seed); per resample a's draw comes before b's. Raises ValueError when a side has
    fewer than min_n values or b holds a 0."""
    check_ratio_inputs(a, b, min_n)
    rng = random.Random(seed)
    med = statistics.median
    ratios = sorted(med(rng.choices(a, k=len(a))) / med(rng.choices(b, k=len(b))) for _ in range(resamples))
    tail = (1 - level) / 2
    return percentile(ratios, tail), percentile(ratios, 1 - tail)


def bootstrap_ratio_paired(a: dict, b: dict, resamples: int = 10000, seed: int = 0,
                           level: float = 0.95, min_n: int = MIN_REPETITIONS) -> tuple[float, float] | None:
    """Like bootstrap_ratio, but the repetition indices (the dict keys, which must be the same) are drawn jointly;
    None when the indices differ."""
    if not a or set(a) != set(b):
        return None
    check_ratio_inputs(list(a.values()), list(b.values()), min_n)
    idx = sorted(a, key=str)
    rng = random.Random(seed)
    med = statistics.median
    ratios = []
    for _ in range(resamples):
        pick = rng.choices(idx, k=len(idx))
        ratios.append(med([a[i] for i in pick]) / med([b[i] for i in pick]))
    ratios.sort()
    tail = (1 - level) / 2
    return percentile(ratios, tail), percentile(ratios, 1 - tail)


def interval_verdict(lo: float, hi: float) -> str:
    """Verdict of an interval of a ratio: 'higher' when it lies above 1, 'lower' when below 1, else 'no verdict'."""
    return "higher" if lo > 1 else "lower" if hi < 1 else "no verdict"


def combine_flags(verdict: str, flags: list[bool | None]) -> str:
    """Run word of a verdict under flags: 'flagged' when any flag is raised, else 'incomplete' when any flag is
    None (its input is missing), else the verdict."""
    if any(f for f in flags):
        return "flagged"
    if any(f is None for f in flags):
        return "incomplete"
    return verdict


def final_word(first: str, second: str | None) -> str:
    """Final word of a point measured once and re-run when flagged: an unflagged first run word stands; a flagged
    one needs the re-run (second, or None when there is none: 'flagged'), whose word stands unless it is flagged
    too (then 'no verdict')."""
    if first != "flagged":
        return first
    if second is None:
        return "flagged"
    return "no verdict" if second == "flagged" else second


def load_reps(spec: str, key: list[str], rows_field: str | None, metric: str, rep_field: str,
              where: list[tuple[str, str, str]]) -> tuple[str, dict[tuple, dict]]:
    """LABEL=PATH of per-repetition rows -> {key: {repetition index: metric value}}; a repeated index is refused."""
    label, sep, path = spec.partition("=")
    if not sep or not label or not path:
        raise ValueError(f"--table {spec!r}: expected LABEL=PATH")
    out: dict[tuple, dict] = {}
    for n, row in enumerate(read_rows(path, rows_field)):
        if not keep(row, where):
            continue
        v = number(field(row, metric))
        if v is None:
            continue
        rep = field(row, rep_field)
        rep = n if rep is None else rep
        reps = out.setdefault(key_of(row, key), {})
        if rep in reps:
            raise ValueError(f"{label}: repetition {rep!r} twice at {key_of(row, key)}; narrow with --where")
        reps[rep] = v
    return label, out




def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("summarize")
    s.add_argument("inputs", nargs="+")
    s.add_argument("--key", required=True)
    s.add_argument("--metric", action="append", required=True)
    s.add_argument("--rows-field")
    s.add_argument("--where", action="append", default=[],
                   help="NAME=VALUE or NAME~REGEX row filter (repeatable)")
    s.add_argument("--product", action="append", default=[],
                   help="NAME=A*B: add metric NAME, the per-row product of fields A and B, before grouping "
                        "(e.g. TPOT times decoded tokens per iteration = time per decode step; repeatable)")
    s.add_argument("--list-sum", action="append", default=[],
                   help="NAME=LIST:VALUE[:FIELD~REGEX]: add metric NAME, per row the sum of VALUE over the elements "
                        "of its list LIST whose FIELD matches REGEX (e.g. one kernel's p50 among a case's profiled "
                        "kernels; repeatable)")
    s.add_argument("--weighted-sum", action="append", default=[],
                   help="NAME=KEY_REGEX*COUNT: append group NAME, COUNT x the one group whose key matches KEY_REGEX "
                        "(repeatable; terms of one NAME add up, e.g. a step's calls of several cases)")
    s.add_argument("--drop-above", type=float, default=None,
                   help="leave out --metric values above this (not --product or --list-sum ones) and count them "
                        "in <metric>_dropped")
    s.add_argument("--format", choices=["csv", "json"], default="csv")
    f = sub.add_parser("fit")
    f.add_argument("inputs", nargs="+", help="summary tables (summarize's output), pooled")
    f.add_argument("--metric", required=True, help="the metric (its _median column when present)")
    f.add_argument("--x", required=True, help="FIELD~REGEX: x is the number REGEX's first group reads from FIELD")
    f.add_argument("--group", help="FIELD~REGEX: rows whose REGEX first group is equal share one line")
    f.add_argument("--predict", action="append", type=float, default=[], help="X: the line's value at X (repeatable)")
    f.add_argument("--rows-field")
    f.add_argument("--where", action="append", default=[], help="NAME=VALUE or NAME~REGEX row filter (repeatable)")
    f.add_argument("--format", choices=["csv", "json"], default="csv")
    pv = sub.add_parser("pivot")
    pv.add_argument("input", help="compare --format json output")
    pv.add_argument("--value", required=True, help="the table label whose median each cell shows first")
    pv.add_argument("--metric", help="with a several-metric compare (a JSON object): the metric to lay out")
    pv.add_argument("--split", help="REGEX with three groups (group, row, column) searched in the key's fields "
                                    "joined by ','; default the key's three fields")
    pv.add_argument("--axes", default="row \\ column", help="the row-label column's heading")
    pv.add_argument("--value-name", help="the cell value's name in each group's heading (default '<value> median')")
    pv.add_argument("--value-digits", type=int, default=0)
    pv.add_argument("--ratio-digits", type=int, default=2)
    bd = sub.add_parser("bound")
    bd.add_argument("table", help="a summary table (summarize's output), or TABLE+TABLE to pool several")
    bd.add_argument("--key", required=True, help="the table's one key column (the group names)")
    bd.add_argument("--metric", required=True, help="the metric (its _median, _min and _max columns)")
    bd.add_argument("--check", action="append", required=True,
                    help="NAME:A<=B*FACTOR: pass when group A's median <= FACTOR x group B's (repeatable)")
    bd.add_argument("--rows-field")
    c = sub.add_parser("compare")
    c.add_argument("--table", action="append", required=True, help="LABEL=PATH")
    c.add_argument("--key", required=True)
    c.add_argument("--metric", action="append", required=True,
                   help="metric to compare (repeatable: one table per metric, in the given order)")
    c.add_argument("--ratio", action="append", default=[], help="A/B, labels of --table")
    c.add_argument("--scale", action="append", default=[], help="LABEL=FACTOR applied to that table's values")
    c.add_argument("--rows-field")
    c.add_argument("--alias", action="append", default=[], help="SOURCE=KEY column rename, e.g. batch_size=B")
    c.add_argument("--where", action="append", default=[], help="NAME=VALUE or NAME~REGEX row filter (repeatable)")
    c.add_argument("--pool", action="store_true", help="pool several rows of one key instead of refusing them")
    c.add_argument("--key-divide", action="append", default=[],
                   help="LABEL=COL/N: divide that table's key column by N (align per-rank batches)")
    c.add_argument("--digits", type=int, default=1)
    c.add_argument("--ratio-digits", type=int, default=2)
    c.add_argument("--bounds", action="store_true", help="print conservative ratio bounds")
    c.add_argument("--consensus", action="append", default=[],
                   help="NAME=A/B,C/D: append column NAME, the verdict all those --ratio columns share "
                        "('higher'/'lower'), else 'no verdict' (repeatable)")
    c.add_argument("--ratio-of", action="append", default=[],
                   help="NAME=A/B:C/D: append column NAME, the ratio (A/B)/(C/D) of two --ratio columns with bounds "
                        "[lo1/hi2, hi1/lo2] and 'higher'/'lower' only when they exclude 1 (repeatable)")
    c.add_argument("--spread", help="NAME=A/B,C/D: append column NAME, the largest |r - 1| over those --ratio "
                                    "columns, and mark every other ratio 'even' within 2 x NAME, else 'apart'")
    c.add_argument("--even-by", action="append", default=[],
                   help="NAME=S: mark the --ratio/--ratio-of column NAME 'even' when |NAME - 1| <= 2 x |S - 1|, S "
                        "another such column (its own spread, e.g. its second run over its first), else 'apart', "
                        "overriding --spread (repeatable)")
    c.add_argument("--format", choices=["md", "json"], default="md")
    a = ap.parse_args(argv)
    if a.cmd == "pivot":
        try:
            with open(a.input, encoding="utf-8") as fh:
                data = json.load(fh)
            if isinstance(data, dict):
                if not a.metric or a.metric not in data:
                    raise ValueError(f"{a.input} holds metrics {sorted(data)}: give --metric")
                data = data[a.metric]
            elif a.metric:
                raise ValueError(f"{a.input} is a one-metric compare: no --metric")
            sys.stdout.write(pivot_tables(data, a.value, a.split, a.axes, a.value_name, a.value_digits, a.ratio_digits))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            ap.error(str(exc))
        return 0
    if a.cmd == "fit":
        specs = []
        for name, spec in (("--x", a.x), ("--group", a.group)):
            if spec is None:
                specs.append(None)
                continue
            fld, sep, rx = spec.partition("~")
            if not sep or not fld or not rx:
                ap.error(f"{name} {spec!r}: expected FIELD~REGEX")
            try:
                if re.compile(rx).groups < 1:
                    ap.error(f"{name} {spec!r}: the regex needs a group")
            except re.error as exc:
                ap.error(f"{name} {spec!r}: {exc}")
            specs.append((fld, rx))
        try:
            where = parse_where(a.where)
            rows = [r for p in a.inputs for r in read_rows(p, a.rows_field) if keep(r, where)]
            out = fit_groups(rows, a.metric, specs[0], specs[1], a.predict)
        except ValueError as exc:
            ap.error(str(exc))
        write_rows(out, a.format, sys.stdout)
        return 0
    key = [k for k in a.key.split(",") if k]
    if a.cmd == "bound":
        if len(key) != 1:
            ap.error("bound needs a one-column --key")
        try:
            checks = parse_bounds(a.check)
            _, table = load_table("t=" + a.table, key, a.rows_field, a.metric)
            if "+" in a.table:
                table = {k: {**v, key[0]: k[0]} for k, v in table.items()}
            results = bound_checks(table, a.metric, checks)
        except ValueError as exc:
            ap.error(str(exc))
        for r in results:
            print(f"check {r['check']} {'pass' if r['pass'] else 'fail'}: A={r['a']} {r['a_median']:.4g} "
                  f"[{r['a_min']:.4g}, {r['a_max']:.4g}] B={r['b']} {r['b_median']:.4g} "
                  f"[{r['b_min']:.4g}, {r['b_max']:.4g}] A/B={r['ratio']:.4f} limit={r['limit']:g}")
        failed = sum(1 for r in results if not r["pass"])
        print("bound PASS" if not failed else f"bound FAIL: {failed} of {len(results)} checks failed")
        return 0 if not failed else 1
    try:
        where = parse_where(a.where)
    except ValueError as exc:
        ap.error(str(exc))
    if a.cmd == "summarize":
        try:
            products = parse_products(a.product, set(key) | set(a.metric))
            sums = parse_list_sums(a.list_sum, set(key) | set(a.metric) | {n for n, _, _ in products})
            weighted = parse_weighted(a.weighted_sum)
        except ValueError as exc:
            ap.error(str(exc))
        rows = [r for p in a.inputs for r in read_rows(p, a.rows_field) if keep(r, where)]
        metrics = a.metric + [n for n, _, _ in products] + [s_[0] for s_ in sums]
        try:
            rows = add_list_sums(add_products(rows, products), sums)
            out = summarize(rows, key, metrics, a.drop_above, a.metric)
            out += weighted_rows(out, key, metrics, weighted)
        except ValueError as exc:
            ap.error(str(exc))
        write_rows(out, a.format, sys.stdout)
        return 0
    dup = sorted({m for m in a.metric if a.metric.count(m) > 1})
    if dup:
        ap.error(f"--metric {dup[0]!r} given more than once")
    aliases = dict(x.split("=", 1) for x in a.alias)
    ratios = [tuple(r.split("/", 1)) for r in a.ratio]
    scales = {k: float(v) for k, v in (x.split("=", 1) for x in a.scale)}
    ratio_names = [f"{x}/{y}" for x, y in ratios]
    groups: dict[str, list[str]] = {}
    for spec in a.consensus:
        name, sep, names = spec.partition("=")
        listed = [q for q in names.split(",") if q]
        if not sep or not name or not listed:
            ap.error(f"--consensus {spec!r}: expected NAME=A/B,C/D")
        if name in groups or name in ratio_names:
            ap.error(f"--consensus {spec!r}: column {name!r} already exists")
        unknown = [q for q in listed if q not in ratio_names]
        if unknown:
            ap.error(f"--consensus {spec!r}: {unknown[0]!r} is not a --ratio")
        groups[name] = listed
    ratios_of: dict[str, tuple[str, str]] = {}
    for spec in a.ratio_of:
        name, sep, pair = spec.partition("=")
        q1, colon, q2 = pair.partition(":")
        if not sep or not name or not colon:
            ap.error(f"--ratio-of {spec!r}: expected NAME=A/B:C/D")
        if name in ratios_of or name in ratio_names or name in groups:
            ap.error(f"--ratio-of {spec!r}: column {name!r} already exists")
        unknown = [q for q in (q1, q2) if q not in ratio_names and q not in ratios_of]
        if unknown:
            ap.error(f"--ratio-of {spec!r}: {unknown[0]!r} is not a --ratio or an earlier --ratio-of")
        ratios_of[name] = (q1, q2)
    spread = None
    if a.spread:
        name, sep, names = a.spread.partition("=")
        listed = [q for q in names.split(",") if q]
        if not sep or not name or not listed:
            ap.error(f"--spread {a.spread!r}: expected NAME=A/B,C/D")
        if name in ratios_of or name in ratio_names or name in groups:
            ap.error(f"--spread {a.spread!r}: column {name!r} already exists")
        unknown = [q for q in listed if q not in ratio_names]
        if unknown:
            ap.error(f"--spread {a.spread!r}: {unknown[0]!r} is not a --ratio")
        spread = (name, listed)
    even_by: dict[str, str] = {}
    for spec in a.even_by:
        name, sep, by = spec.partition("=")
        if not sep or not name or not by or name == by:
            ap.error(f"--even-by {spec!r}: expected NAME=S, two different columns")
        if name in even_by:
            ap.error(f"--even-by {spec!r}: {name!r} given twice")
        unknown = [q for q in (name, by) if q not in ratio_names and q not in ratios_of]
        if unknown:
            ap.error(f"--even-by {spec!r}: {unknown[0]!r} is not a --ratio or --ratio-of")
        even_by[name] = by
    results: dict[str, tuple[list[str], list[dict]]] = {}
    for metric in a.metric:
        # Tables are loaded per metric: pooling ("+" or --pool) writes only that metric's columns.
        try:
            tables = dict(load_table(t, key, a.rows_field, metric, aliases, where, a.pool) for t in a.table)
        except ValueError as exc:
            ap.error(str(exc))
        for spec in a.key_divide:
            label, rest = spec.split("=", 1)
            col, n = rest.split("/")
            i = key.index(col)
            tables[label] = {k[:i] + (k[i] / float(n) if k[i] / float(n) != int(k[i] / float(n)) else int(k[i] / float(n)),)
                             + k[i + 1:]: v for k, v in tables[label].items()}
        for a_, b_ in ratios:
            if a_ not in tables or b_ not in tables:
                ap.error(f"--ratio {a_}/{b_}: unknown label")
        results[metric] = (list(tables),
                           compare_tables(tables, metric, ratios, scales, groups, ratios_of, spread, even_by))
    write_compare(results, key, ratio_names + list(ratios_of), a.format, a.digits, a.ratio_digits, a.bounds,
                  sys.stdout, list(groups), spread[0] if spread else None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
