#!/usr/bin/env python3
"""Tabulate InferenceX's published results for one model on one GPU, each row beside the recipe that binds it (the
--inferencex checkout's matrix, or with --bind-at-producer its own producing commit's), and judge TokenSpeed points
against them (--position, --cells, --curve).

Glue around InferenceX's own owners (read only): it fetches through
``infx.klaud.api.fetch`` (the dashboard API https://inferencex.semianalysis.com/api/v1), finds each
row's producing commit with ``infx.results.published_curve.producer`` and the workflow-info feed,
computes the dashboard's interactivity and physical GPUs with ``infx.results.published_metrics``,
generates the checkout's matrix points with ``infx.matrix.revision.Revision`` and
``published_curve.points``, and resolves each point's srt-slurm variant with
``published_curve.variant``. A row binds to a checkout point "exact" when framework, recipe
fingerprint and concurrency match (the recipe is unchanged since the published run), else "layout"
when framework, TP, EP, DP-attention, KV offload, spec method, concurrency and disaggregation match
(the recipe changed), else "none".

Writes <out>/table.json, <out>/table.csv and <out>/table.md; prints the markdown table. Every API
response is saved under <out>/responses/ (decoded body by SHA-256, and an index by URL with the read
time); --replay <dir> rebuilds the table from such a saved read instead of the live API.

--as-of DATE reads the rows the dashboard showed as of that day instead of its latest ones (the benchmarks read with
date=DATE and exact=false, as InferenceX's infx.workflows.signoff_facts reads them): a row a later run of the same
configuration has replaced since (its id gone from the latest read) is read again from the API. table.json records
"as_of"; the saved responses keep the dated URL, so --replay with the same --as-of rebuilds it.

--bind-at-producer <InferenceX Git clone> binds each row at its own producing commit instead of the --inferencex
checkout (one checkout's matrix holds only the recipes current at it, so no single commit binds every engine's rows
"exact"): per producer commit, `git archive` of that commit of the clone, with the utils/srt-slurm commit its gitlink
pins archived at its path from --srt-slurm (default: the clone's initialized submodule), into a temporary directory;
that tree's own generator gives the matrix (infx.matrix.revision.Revision) and its own published_curve.variant the
variant selector (the reader's, --inferencex, for a commit without one). A commit the clone lacks is fetched with
published_curve.fetch_commit. Every row records bound_commit, srt_slurm_commit, variant_code (whose variant() resolved
it) and bind_note; table.json's "binding" lists each commit with its rows and matrix points. A row without a producer
commit binds at the --inferencex checkout (bind_note says so).

--position <table.json> --point <dir> [--point <dir> ...] --toolkit <toolkit checkout> puts TokenSpeed
points beside the reference rows of a saved table.json at the same GPU count and concurrency: per
(configuration, GPUs, concurrency, TokenSpeed commit, amd-tracking commit) the median and [min, max]
over admissible repetitions of each metric, their ratio to each reference row, and the same-cell verdict (verdict():
a point beside the reference rows at its own GPU count and concurrency) on output and on total throughput per GPU;
--curve adds the curve rule (CURVE_RULE: any layout and GPU count, on the curve). The median/range/ratio
arithmetic is the toolkit's numerics/range_compare.py; throughput, interactivity and the request error rate are
InferenceX's (infx.klaud.reporting, infx.results.published_metrics). A point directory keep_point.sh --failed marked (failed.json: the
client wrote no aggregate, e.g. a server crash, or an empty one) is listed as a repetition that is not admissible,
with the reason and no metric value; it never enters a summary. A repetition counts only when the AgentX profile was configured
for the scenario's duration: the --benchmark-duration of the argv InferenceX ran (aiperf/
benchmark_command.txt) at least --min-benchmark-duration-s; the measured duration_seconds is listed
beside it, not gated. Nor does a repetition whose agentx argv (the same file) sets --warmup-requests-per-lane (InferenceX's
fast mode, AIPERF_EXPERIMENTAL_FAST=1, sets 1: the toolkit's manage_server.py --client-fast-warmup), or, without that
argv, whose run.json point entry says "warmup": "infx-fast" (manage_server.py --fast-warmup-measure; read as 1) or
"per-lane-N" (manage_server.py --warmup-requests-measure, from --client-warmup-requests; read as N): the
scenario's warmup is the agentx preset's. A point whose emitted job overrode a recipe variable beyond logging, traces,
ports and state paths (recipe_env_overrides; OBSERVATION_ONLY_RECIPE_ENV) is labelled <config>+VAR=VALUE..., a group of
its own. A fast-warmup configuration is labelled <config>+warmup<N>, so it never joins a group of
standard-warmup repetitions (--position, --cells, --curve, --curve-config) whatever --min-duration-s admits, and it is
never screen-eligible for --profile-cut-s (a ratio over mixed warmup kinds is what the toolkit's agentx_probe.py refuses;
it owns fast-warmup screens). The commits are run.json's tokenspeed_source_check.head and
amd_tracking_source.head. Writes <out>/positioning.json and <out>/positioning.md. A point is labelled by its
directory's basename (the measuring request's ID) and the SHA-256 of its SHA256SUMS (keep_point.sh), never by a
host path: positioning.md prints "<basename> (SHA256SUMS <sha256>)"; the json's per-repetition "point" and
"point_sha256sums" hold the label and "dir" the directory as given (read by no tool; it locates the files on the
host that ran --position).

--admission-from <tree> re-derives each repetition's measurement-window and point verdicts from the kept files
through that tree's gpu_admission.py (`rejudge`, run as a subprocess: ADMISSIBILITY_RULE and the sampler-gap
rule), in place of run.json's recorded point verdict and the measurement record's admissibility: an amd-tracking
tree's apps/shared/gpu_admission.py, or a toolkit tree's serving/gpu_admission.py (the port the toolkit's
serving/manage_server.py judges with); ADMISSION_KINDS. It records which tool judged (rule.admission_from: tree,
tool path and SHA-256, the tree's HEAD commit; for a toolkit tree also "owner": "toolkit" and the tool's path in
the tree, and each repetition's "toolkit_commit" in place of "amd_tracking_commit"), refuses the file with
uncommitted changes, and lists each tolerated gap in the repetition table.

--admission-kv-table FILE (needs --admission-from a tree whose gpu_admission.py rejudge takes --kv-table) passes
`--kv-table FILE` to every rejudge: each point's KV check (KV_CAPACITY_RULE, the condition a load window with only
sampler gaps must meet) is re-derived against FILE, a kv-capacity table in amd-tracking's format (e.g. the toolkit's
serving/config/kv-capacity/<model>.json for a layout amd-tracking's table lacks), in place of the stored
kv-capacity-check.json; rule.admission_from records the table's path and SHA-256 and positioning.md names it.

--samples POINT_DIR:MEASURE=FILE (repeatable; needs --admission-from) passes FILE to that point's
`gpu_admission.py rejudge --samples MEASURE=FILE`: the measurement window's samples.jsonl sealed outside the
point (a point kept before keep_point.sh kept samples). rejudge uses it only when its SHA-256 equals the stored
verdict's samples_file.sha256; positioning.md lists each such file by basename with its SHA-256.

--equivalent-tokenspeed REPO A B (and --equivalent-amd-tracking REPO A B) pools repetitions at commits A and B into
one group after verifying with `git diff --name-only A B` in REPO that every changed path is documentation (*.md);
any other path is refused. --equivalent-tokenspeed-additions / --equivalent-amd-tracking-additions REPO A B also
accept paths B adds (a new serving configuration and its test): no file of A other than documentation is modified,
deleted or renamed, so nothing a repetition at A ran has changed.

--engine-point lets --position read a reference engine's run (the toolkit's serving/manage_server.py serving ATOM, SGLang
or vLLM by an InferenceX recipe): a repetition whose aggregate's framework is atom, sglang or vllm (ENGINE_POINT_FRAMEWORKS) and
whose run.json has no tokenspeed_source_check is not refused for that check (a present check that is not "ok" still is),
and each repetition records its "framework" and, from the aggregate's server_metrics, "requests" (completed in the
profile) and "server_gpu_cache_hit_rate". positioning.json's "repetition_ratios" and a positioning.md section list
every repetition, admissible or not, beside each reference row at its GPU count and concurrency with run / row ratios
of POSITION_METRICS and ENGINE_POINT_METRICS (requests, server prefix-cache hit) (one run each: no range, no verdict). The groups, summaries and verdicts do not depend on it; without it neither
"framework", "repetition_ratios" nor that section is written.

--profile-cut-s S [S ...] (repeatable) is a screen, never admissible and never a verdict: per repetition with an
aggregate, InferenceX's metrics recomputed over the requests an `agentx profile --benchmark-duration S` would
have kept, with InferenceX's own code: the profiling records of aiperf/profile_export.jsonl as
infx.results.agentic.artifacts.load_records_with_accounting loads them, kept when request_end_ns <= t0 + S
(t0 = the earliest credit_issued_ns of those records), then request_metrics.compute_latency_stats and
compute_throughput_stats (per GPU = / the aggregate's num_gpus) and published_metrics.interactivity. Per group
the median and [min, max] at each cut over its screen-eligible repetitions (admissible, or inadmissible only by
the configured-duration rule, so short screen profiles count and disturbed ones do not), beside the same
repetitions' full aggregates; with several groups, each group's same-cut ratio of medians over the baseline group
(--profile-cut-over COMMIT_LABEL, default the first) and its difference in points from the full-run ratio. Writes positioning.json "profile_cut" and a
"Screen cuts" section of positioning.md.

--cells (with --position) also writes <out>/cells.json and <out>/cells.md: one cell per reference row of the table, the
row beside TokenSpeed's best configuration point at its GPU count and concurrency and every other configuration
measured there. Best is, among the groups with --min-repetitions admissible repetitions, the one ahead on the match
rule against that row (beats, then matches, then behind) and, at the same verdict, the highest median output
throughput per GPU. A cell without such a group is "incomplete" (its best is the group with the most admissible
repetitions, with "K of N admissible"), or "pending this round" when --pending GPUS:CONC=REASON names it;
--out-of-scope ID=REASON lists a row as out of scope with the reason.

--curve (with --position) also writes <out>/curve.json (positioning.json's rule kept as "positioning_rule") and
<out>/curve.md: the curve verdict rule, "matching is judged on the curve, with any
layout" (CURVE_RULE states the interpretation in full; its per-axis disjoint-range test is range_compare's, as
verdict()'s); a --target or --context with --position turns --curve on. Each --target ID (every row when none is
named) and each --context ID is judged against every
configuration point of any GPU count and layout (median and [min, max] over --min-repetitions admissible
repetitions) and against the straight line
between two points of one configuration at adjacent measured concurrencies, in the (P90 interactivity, total tok/s/GPU)
plane with output tok/s/GPU interpolated the same way: verdict beats / matches / behind, the holding point or segment,
point/target and target/point on total, output and P90 interactivity for it and for the nearest single point, and the
repetitions each point rests on. --curve-config NAME=CONFIG,CONFIG[,...] (repeatable) draws the listed serving
configurations as one curve named NAME (a NAME that is another measured or listed configuration's name is refused:
its points would join the curve unchecked): their points join into segments as one configuration's, after checking that
every repetition's emitted server argv (recipe_argv in its *.emit.json) is the same apart from the per-concurrency
slot settings (CURVE_SLOT_FLAGS: --max-num-seqs and the CUDA-graph capture sizes that follow it) and the ports
(CURVE_PORT_FLAGS), with the same recipe and common-script SHA-256; refused otherwise. Each segment lists its ends'
configurations.

--rank-rule geomean-total-p90 (with --position) ranks the concurrencies by rule R (RANK_RULE, printed in the output):
the --point directories are the target engine's hours (TokenSpeed's), --rank-reference-point DIR (repeatable) the
reference engine's (vLLM's, read with --engine-point's waiver), --rank-spread target=A,B and --rank-spread reference=A,B
each engine's repeated pair of full hours, and --rank-row ID (repeatable, one per C) the published rows. At each C both
engines have, r_T and r_I are the target's medians over the reference's (total tok/s/GPU, P90 interactivity, each over
the admitted hours: the summary --position takes, through range_compare), s(C) = sqrt(r_T x r_I); each engine's one-hour
relative SD per axis sigma = |h1 - h2| / sqrt(2) / mean over its pair, sigma_s(C) = 1/2 x sqrt of the four squared
sigmas, and the worst point is called only beyond 2 x sqrt(sigma_s(C_min)^2 + sigma_s(C_next)^2), else the points within
that bound of the minimum are named as tied (RANK_SPREAD_RULE, printed). The published basis divides by each
--rank-row's values, the reference's sigma 0, and says whether its verdict differs; each --rank-row is listed with the
table's other rows of its engine, GPUs and C and whether each is newer. Beside the ranking, never ranked: per C and
engine the median and [min, max] of total and output tok/s/GPU, P90 interactivity, ITL p90, TTFT p50 and p90 and, where
the point has the client records, pooled ms per output token and mean request time, from the toolkit's
serving/request_times.py (their owner, run as a subprocess with --json -). Several builds (GROUP_KEY) of one engine at
one C are refused. --rank-provisional (RANK_PROVISIONAL_RULE) lets inadmissible hours stand in where an engine has no
admissible one at a C, or for a spread pair, every value they touch labelled provisional. Writes <out>/rank.json and
<out>/rank.md (appended to the printed output); positioning.json and positioning.md are unchanged.

--budget <table.json> (no --point) writes <out>/budget.json and <out>/budget.md: what each --target row (every row
when none is named) asks of one GPU, the work a layout must fit to reach it (BUDGET_RULE states the arithmetic):
sessions per GPU, input, computed (uncached) prefill and output tokens per second per GPU, the requests decoding at
once per GPU (Little's law on the median ITL), the decode round the row's median and P90 ITL imply at --acceptance
(required: the scenario's forced acceptance length), and for each --prefill-rate NAME=TOK_S (a layout's measured
prefill tokens per second per GPU) the share of each second its prefill takes and the decode round that would leave.

The scenario is the caller's input, never a default: --position needs --dataset, --min-benchmark-duration-s and
--min-repetitions (for InferenceX's AgentX points of DeepSeek V4.1 Flash: semianalysisai/cc-traces-weka-062126, 3600
and the repetitions a caller's rule asks), --budget needs --acceptance (3.51, InferenceX's forced length for DeepSeek
V4.1 Flash). cells.md prints the achieved acceptance
length beside each point's forced one, "(forced X)": forced_acceptance() reads it from the server command the point
recorded (run.json's recipe_argv record, else its *.emit.json): TokenSpeed's --synthetic-acceptance-length (the
recipe's RECIPE_SYNTHETIC_ACCEPTANCE), vLLM's --speculative-config synthetic_acceptance_length or SGLang's
SGLANG_SIMULATE_ACC_LEN; "(forced unknown)" when the record has none.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import io
import json
import os
import re
import shlex
import subprocess
import sys
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

FIELDS = [
    "id", "engine", "image", "layout", "gpus", "scenario", "conc", "tput_per_gpu",
    "output_tput_per_gpu", "intvty_p90", "intvty_median", "p90_intvty_field", "median_intvty_field",
    "ttft_p90_s", "ttft_median_s", "itl_p90_ms", "itl_median_ms", "full_response_itl_p90_ms",
    "duration_s", "requests", "server_gpu_cache_hit_rate", "spec", "date", "run_started_at",
    "run_url", "producer_commit", "pull", "matrix_entry", "matrix_exp_name", "srt_recipe",
    "variant_selector", "variant_code", "bind", "bound_commit", "srt_slurm_commit", "bind_note", "head_fingerprint",
    "row_fingerprint", "source_url", "read_at",
]


def layout(row: dict) -> str:
    """The deployment as InferenceX's row describes it."""
    def side(prefix: str) -> str:
        tp, ep = row.get(f"{prefix}_tp"), row.get(f"{prefix}_ep")
        dpa = "+DPA" if row.get(f"{prefix}_dp_attention") else ""
        return f"TP{tp}" + (f"/EP{ep}" if ep and ep > 1 else "") + dpa
    kv = (row.get("metrics") or {}).get("kv_offloading")
    offload = row.get("offload_mode") or kv
    if kv and kv != "none":
        tail = f" kv-offload={kv}"
    elif offload and offload not in ("off", "none"):
        tail = f" offload={offload}"
    else:
        tail = ""
    if row.get("disagg"):
        return (f"disagg {row.get('prefill_num_workers')}P {side('prefill')} "
                f"({row.get('num_prefill_gpu')} GPU) + {row.get('decode_num_workers')}D "
                f"{side('decode')} ({row.get('num_decode_gpu')} GPU){tail}")
    return side("prefill") + tail


def entry_keys(revision, models: list[str], precision: str, hardware: str) -> dict:
    """amd-master entry name of each (framework, exp-name, conc) the checkout generates."""
    import yaml
    from infx.results.published_curve import runs_on

    found = {}
    for path in revision.master_configs:
        for key, config in (yaml.safe_load(Path(path).read_text()) or {}).items():
            if (isinstance(config, dict) and config.get("model-prefix") in models
                    and str(config.get("precision")).lower() == precision
                    and runs_on(config, hardware)):
                for point in revision.generate([key], []):
                    for conc in point["conc"] if isinstance(point["conc"], list) else [point["conc"]]:
                        found[(point["framework"], point.get("recipe-fingerprint"), conc)] = key
    return found


def recipe_key(point: dict) -> tuple:
    """A matrix point's (framework, recipe fingerprint, concurrency)."""
    return (point["framework"], point.get("recipe-fingerprint"), int(point["conc"]))


def layout_key(framework, tp, ep, dpa, kv, spec, conc, disagg):
    return (framework, tp, ep, bool(dpa), kv or "none", spec, int(conc), bool(disagg))


class _Response:
    """A minimal HTTP response for infx.klaud.api.fetch's opener: status, headers, read()."""

    def __init__(self, body: bytes, headers: dict):
        self.status, self.headers, self._body = 200, headers, body

    def read(self, n: int = -1) -> bytes:
        return self._body if n < 0 else self._body[:n]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class Responses:
    """Records each API response fetch reads (decoded body, by URL), or replays a saved record.

    ``opener`` is passed to infx.klaud.api.fetch. Live, it makes the real request (no redirects,
    as fetch does), keeps the decoded body and hands fetch an identity-encoded copy, so the Feed's
    SHA-256 is that of the saved file. Replaying, it serves the saved body of the same URL and
    fails on a URL the record lacks."""

    def __init__(self, replay: Path | None = None):
        self.replay = replay
        self.index = json.loads((replay / "index.json").read_text()) if replay else {"responses": {}}
        self.bodies: dict[str, bytes] = {}

    def opener(self, request, timeout=None):
        url = request.full_url
        if self.replay is not None:
            entry = self.index["responses"].get(url)
            if entry is None:
                raise KeyError(f"{url}: not in the saved responses {self.replay}")
            body = (self.replay / f"{entry['sha256']}.json").read_bytes()
            if hashlib.sha256(body).hexdigest() != entry["sha256"]:
                raise ValueError(f"{url}: saved body does not match its SHA-256")
            self.bodies[url] = body
            return _Response(body, {"Content-Type": "application/json"})
        from infx.klaud.api import NoRedirects
        import gzip
        with urllib.request.build_opener(NoRedirects()).open(request, timeout=timeout) as live:
            raw = live.read()
            headers = {k: live.headers[k] for k in live.headers.keys()}
        if headers.get("Content-Encoding", "").strip().lower() == "gzip":
            raw = gzip.decompress(raw)
        headers.pop("Content-Encoding", None)
        self.bodies[url] = raw
        return _Response(raw, headers)

    def save(self, out: Path, read_at: str) -> None:
        """Write each body read (live or replayed) as <sha256>.json and index.json (url -> sha256,
        bytes, read time), so an output directory holds the read it was built from."""
        out.mkdir(parents=True, exist_ok=True)
        index = {"read_at": read_at, "responses": {}}
        for url, body in self.bodies.items():
            sha = hashlib.sha256(body).hexdigest()
            (out / f"{sha}.json").write_bytes(body)
            index["responses"][url] = {"sha256": sha, "bytes": len(body)}
        (out / "index.json").write_text(json.dumps(index, indent=1, sort_keys=True) + "\n")


def cell(value) -> str:
    """A markdown table cell: floats to two decimals, None empty."""
    return f"{value:.2f}" if isinstance(value, float) else ("" if value is None else str(value))


# ---- positioning: TokenSpeed points beside the reference rows ----------------------------------

# (key, label, digits); interactivity and throughput are higher-better, TTFT and ITL lower-better.
POSITION_METRICS = [
    ("output_tput_per_gpu", "output tput/GPU (tok/s)", 1),
    ("tput_per_gpu", "total tput/GPU (tok/s)", 1),
    ("intvty_p90", "P90 interactivity (tok/s/user)", 1),
    ("intvty_median", "median interactivity (tok/s/user)", 1),
    ("ttft_p90_s", "P90 TTFT (s)", 3),
    ("ttft_median_s", "median TTFT (s)", 3),
    ("itl_p90_ms", "P90 ITL (ms)", 2),
    ("itl_median_ms", "median ITL (ms)", 2),
    ("acceptance_length", "acceptance length", 2),
]
# Repetitions pool only at the same code: the commits of source_commits are part of the key.
GROUP_KEY = ["config", "gpus", "conc", "tokenspeed_commit", "amd_tracking_commit"]
# --engine-point: the InferenceX aggregate frameworks of the reference engines the toolkit's serving/ serves
ENGINE_POINT_FRAMEWORKS = ("atom", "sglang", "vllm")
# --engine-point's ratios beyond POSITION_METRICS (key, label, digits), from the aggregate's server_metrics as InferenceX
# publishes them (infx/results/agentic/server_metrics.py: total_requests_completed, server_gpu_cache_hit_rate)
ENGINE_POINT_METRICS = [
    ("requests", "requests (completed, profile)", 0),
    ("server_gpu_cache_hit_rate", "server prefix-cache hit (GPU)", 4),
]


def rows_at(reference: dict, gpus, conc) -> list[dict]:
    """The reference rows at a GPU count and concurrency: what position() and repetition_ratios() set a point beside."""
    return [row for row in reference["rows"] if row.get("gpus") == gpus and row.get("conc") == conc]


def row_versus(rc, stat: tuple | None, row: dict, metric: str) -> dict | None:
    """versus() of a (median, min, max) stat against a reference row's value of ``metric``: what position() and
    repetition_ratios() compare; None without a stat or a nonzero numeric row value."""
    value = row.get(metric)
    return versus(rc, stat, value) if stat and isinstance(value, (int, float)) and value else None


def repetition_ratios(rc, reference: dict, reps: list[dict]) -> list[dict]:
    """--engine-point: every repetition (admissible or not) beside each reference row at its GPU count and
    concurrency (rows_at), value / row value per POSITION_METRICS and ENGINE_POINT_METRICS metric through
    row_versus() (one run each, so no range and no verdict): what a reference engine served by the caller gives
    against its own published point."""
    metrics = [m for m, _, _ in POSITION_METRICS + ENGINE_POINT_METRICS]
    out = []
    for r in reps:
        for row in rows_at(reference, r.get("gpus"), r.get("conc")):
            compared = {m: row_versus(rc, (r[m],) * 3 if isinstance(r.get(m), (int, float)) else None, row, m)
                        for m in metrics}
            ratios = {m: None if c is None else c["ratio"] for m, c in compared.items()}
            out.append({"point": r["point"], "point_sha256sums": r.get("point_sha256sums"), "measure": r["measure"],
                        "framework": r.get("framework"),
                        "admissible": r["admissible"], "reasons": r["reasons"], "id": row["id"],
                        "engine": row.get("engine"), "layout": row.get("layout"),
                        "values": {m: r.get(m) for m in metrics},
                        "row_values": {m: row.get(m) for m in metrics}, "ratios": ratios})
    return out


def repetition_ratios_markdown(rows: list[dict]) -> str:
    """repetition_ratios() as the positioning.md section --engine-point appends: one line per repetition, row and
    metric, with the repetition's admissibility."""
    lines = ["### Each repetition against the published rows (--engine-point: a reference engine served here, "
             "one run each; ratios are this run / the row)", "",
             "| point | framework | admissible | row | metric | this run | row | run / row |", "|" + "---|" * 8]
    for x in rows:
        for m, label, digits in POSITION_METRICS + ENGINE_POINT_METRICS:
            lines.append(f"| {point_cell(x)} | {x['framework'] or '-'} | {'yes' if x['admissible'] else 'no'} | "
                         f"{x['engine']} {x['layout']} #{x['id']} | {label} | "
                         f"{num(x['values'][m], digits)} | {num(x['row_values'][m], digits)} | {num(x['ratios'][m], 4)} |")
    return "\n".join(lines) + "\n"


def load_range_compare(toolkit: Path):
    """The toolkit's numerics/range_compare.py as a module (owner of median/range/ratio/overlap)."""
    path = toolkit / "numerics" / "range_compare.py"
    spec = importlib.util.spec_from_file_location("range_compare", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


POINT_SUMS = "SHA256SUMS"


def point_label(directory: Path) -> dict:
    """A point's portable label: its directory's basename (the measuring request's ID) and the SHA-256 of the
    SHA256SUMS keep_point.sh wrote there, None without one."""
    sums = Path(directory) / POINT_SUMS
    return {"point": Path(directory).name, "point_sha256sums": sha256_file(sums) if sums.is_file() else None}


def point_cell(label: dict) -> str:
    """A point_label as positioning.md prints it: "<basename> (SHA256SUMS <sha256>)"."""
    sums = label["point_sha256sums"]
    return f"{label['point']} ({POINT_SUMS} {sums})" if sums else f"{label['point']} (no {POINT_SUMS})"


def git(repo: Path, *args: str, check: bool = False) -> subprocess.CompletedProcess:
    """`git -C REPO ARGS...`, output captured as text."""
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=check)


def group_label(rep: dict, aliases: dict[str, dict[str, str]]) -> tuple:
    """A repetition's GROUP_KEY values, each commit replaced by its pooled label (commit_aliases)."""
    return tuple(aliases.get(k, {}).get(rep[k], rep[k]) for k in GROUP_KEY)


def stat_dict(st: tuple | None) -> dict | None:
    """A range_compare stat (median, min, max) as the {"median", "min", "max"} summary the outputs hold; None for none."""
    return dict(zip(("median", "min", "max"), st)) if st else None


def stat_cell(s, digits) -> str:
    """A markdown cell for a {"median", "min", "max"} summary: the median, then [min, max] unless equal."""
    if not s:
        return "-"
    if s["min"] == s["max"]:
        return f"{s['median']:.{digits}f}"
    return f"{s['median']:.{digits}f} [{s['min']:.{digits}f}, {s['max']:.{digits}f}]"


def group_heading(g: dict) -> str:
    """A group's GROUP_KEY values as positioning.md headings print them."""
    return (f"{g['config']}, {g['gpus']} GPUs, C={g['conc']}, TokenSpeed {g['tokenspeed_commit'] or '-'}, "
            f"amd-tracking {g['amd_tracking_commit'] or '-'}")


def num(x, digits) -> str:
    return "-" if not isinstance(x, (int, float)) else f"{x:.{digits}f}"


def point_aggregates(directory: Path) -> list[Path]:
    """InferenceX AgentX aggregates (JSON objects with request_metrics) at the top of a point dir."""
    out = []
    for path in sorted(directory.glob("*.json")):
        if path.name.endswith(".acceptance.json") or path.name in ("run.json", "server.json"):
            continue
        data = read_json(path)
        if isinstance(data, dict) and isinstance(data.get("request_metrics"), dict):
            out.append(path)
    return out


def measure_name(aggregate: Path) -> str:
    """The client name of an aggregate: agentic-c1.json -> agentic-c1; a flattened copy
    (smoke-agentic-c4__smoke-agentic-c4.json) -> the part after the last '__'."""
    return aggregate.name[:-len(".json")].rsplit("__", 1)[-1]


def emits(directory: Path) -> list[dict]:
    """The emitted jobs' metadata (*.emit.json) in a point directory, in name order."""
    return [read_json(emit) or {} for emit in sorted(directory.glob("*.emit.json"))]


# Recipe variables a job overrides without changing what is served: logging, traces, ports and state paths. Any
# other override (recipe_env_overrides of the emit record) is a variant of its configuration and is named in the
# label, <config>+VAR=VALUE..., so it never joins the configuration's group (a gate-off hour labelled as its
# gate-on configuration would pool with the gate-on hours).
OBSERVATION_ONLY_RECIPE_ENV = frozenset({
    "RECIPE_DECODE_LOG_INTERVAL", "RECIPE_LOG_STATS_INTERVAL", "RECIPE_LOG_REQUEST_STATS", "RECIPE_ITERATION_DETAILS",
    "RECIPE_STEP_RECORD",
    "RECIPE_OTLP_TRACES_ENDPOINT", "RECIPE_TRACE_SAMPLE_RATIO", "RECIPE_STATE_DIR", "RECIPE_DIST_INIT_ADDR",
    # where the memory watchdog writes its dumps, a run path; RECIPE_MEMORY_WATCHDOG_GIB (whether it watches) stays
    "RECIPE_MEMORY_WATCHDOG_DIR",
})


def point_config(directory: Path, run: dict | None) -> str:
    """The serving configuration: the emitted job's config file stem, else recipe:<recipe stem>; then each recipe
    variable the job overrode beyond OBSERVATION_ONLY_RECIPE_ENV, sorted, as +VAR=VALUE."""
    for meta in emits(directory):
        config = meta.get("config")
        if config:
            overrides = meta.get("recipe_env_overrides")
            overrides = overrides if isinstance(overrides, dict) else {}
            variant = "".join(f"+{name}={overrides[name]}" for name in sorted(overrides)
                              if name not in OBSERVATION_ONLY_RECIPE_ENV)
            return Path(config).stem + variant
    command = (((run or {}).get("records") or {}).get("recipe_argv") or {}).get("command") or ""
    for word in command.split():
        if word.endswith(".sh"):
            return "recipe:" + Path(word).stem
    return directory.name


REPETITION_VALUES = (
    "output_tput_per_gpu", "tput_per_gpu", "intvty_p90", "intvty_median", "ttft_p90_s", "ttft_median_s",
    "itl_p90_ms", "itl_median_ms", "acceptance_length", "benchmark_duration_s", "duration_s", "request_errors",
    "requests_profiled_total", "request_error_rate", "requests_total", "requests_profiled", "requests_warmup",
)


def source_commits(run: dict | None) -> tuple[str | None, str | None]:
    """The (TokenSpeed, amd-tracking) commits a run measured: run.json's tokenspeed_source_check.head
    and amd_tracking_source.head (manage_server.py run), None where absent."""
    run = run if isinstance(run, dict) else {}
    return ((run.get("tokenspeed_source_check") or {}).get("head"),
            (run.get("amd_tracking_source") or {}).get("head"))


# The forced (synthetic) acceptance length in a recorded server command: (where, how to read the value)
FORCED_ACCEPTANCE_FLAGS = ("--synthetic-acceptance-length",)  # TokenSpeed (RECIPE_SYNTHETIC_ACCEPTANCE)
FORCED_ACCEPTANCE_JSON_FLAGS = {"--speculative-config": "synthetic_acceptance_length"}  # vLLM
FORCED_ACCEPTANCE_ENV = ("SGLANG_SIMULATE_ACC_LEN",)  # SGLang


def recorded_commands(directory: Path, run: dict | None) -> list[tuple[str, dict]]:
    """A point's recorded server commands ({"argv", "env"}), each with its source: run.json's recipe_argv record
    (the --print-argv output manage_server.py ran: the JSON record line, the last line that is one), then each
    *.emit.json's recipe_argv."""
    out = []
    output = ((((run or {}).get("records") or {}).get("recipe_argv") or {}).get("output")) or ""
    for line in reversed(output.splitlines()):
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if isinstance(record, dict) and isinstance(record.get("argv"), list):
            out.append(("run.json recipe_argv", record))
            break
    for meta in emits(directory):
        ra = meta.get("recipe_argv") or {}
        if isinstance(ra.get("argv"), list):
            out.append(("emit.json recipe_argv", ra))
    return out


def forced_value(command: dict) -> tuple[float, str] | None:
    """The forced acceptance length one server command sets and the setting that sets it, else None."""
    argv = [str(w) for w in command.get("argv") or []]
    for i, word in enumerate(argv):
        flag, eq, inline = word.partition("=")
        value = inline if eq else (argv[i + 1] if i + 1 < len(argv) else None)
        if flag in FORCED_ACCEPTANCE_FLAGS and value is not None:
            try:
                return float(value), flag
            except ValueError:
                continue
        if flag in FORCED_ACCEPTANCE_JSON_FLAGS and value is not None:
            try:
                config = json.loads(value)
            except ValueError:
                continue
            key = FORCED_ACCEPTANCE_JSON_FLAGS[flag]
            if isinstance(config, dict) and isinstance(config.get(key), (int, float)):
                return float(config[key]), f"{flag} {key}"
    env = command.get("env") or {}
    for name in FORCED_ACCEPTANCE_ENV:
        try:
            return float(env[name]), name
        except (KeyError, TypeError, ValueError):
            continue
    return None


def forced_acceptance(directory: Path, run: dict | None) -> dict:
    """{"value", "setting", "source"}: the forced acceptance length the point's recorded server command set (the
    first of recorded_commands that sets one), all None when none does."""
    for source, command in recorded_commands(directory, run):
        found = forced_value(command)
        if found is not None:
            return {"value": found[0], "setting": found[1], "source": source}
    return {"value": None, "setting": None, "source": None}


def forced_cell(values: list | None) -> str:
    """cells.md's "(forced X)": the distinct forced acceptance lengths of a point's repetitions; "unknown" for a
    repetition without one."""
    shown = [f"{v:g}" if isinstance(v, (int, float)) else "unknown" for v in values or [None]]
    return f"(forced {', '.join(shown)})"


def repetition_record(directory: Path, aggregate: str | None, name: str, config: str, gpus, conc,
                      reasons: list[str], values: dict, run: dict | None, rejudged: dict | None = None) -> dict:
    """One repetition as --position lists it: its point_label and the directory as given ("dir"); admissible
    when no reason holds; its TokenSpeed and amd-tracking commits (source_commits of its run.json); every
    REPETITION_VALUES key, None where the point has no value."""
    tokenspeed_commit, amd_tracking_commit = source_commits(run)
    out = {**point_label(directory), "dir": str(directory), "aggregate": aggregate, "measure": name, "config": config,
           "gpus": gpus, "conc": conc, "tokenspeed_commit": tokenspeed_commit,
           "amd_tracking_commit": amd_tracking_commit, "admissible": not reasons, "reasons": reasons,
           **{k: values.get(k) for k in REPETITION_VALUES}}
    forced = forced_acceptance(directory, run)
    out["forced_acceptance_length"] = forced["value"]
    out["forced_acceptance"] = forced
    if rejudged is not None:  # --admission-from only
        out["admission_rejudged"] = rejudged
    return out


ADMISSION_TOOL = Path("apps") / "shared" / "gpu_admission.py"  # amd-tracking's, the original owner
TOOLKIT_ADMISSION_TOOL = Path("serving") / "gpu_admission.py"  # the toolkit's port, manage_server.py's judge
# --admission-from's tree kinds (the same rejudge interface in each): the file that judges, the key a re-judged
# repetition records the tree's HEAD under, and how an inadmissible reason names the judge
ADMISSION_KINDS = {
    "amd-tracking": {"tool": ADMISSION_TOOL, "commit_key": "amd_tracking_commit", "judge": "gpu_admission.py"},
    "toolkit": {"tool": TOOLKIT_ADMISSION_TOOL, "commit_key": "toolkit_commit",
                "judge": f"toolkit {TOOLKIT_ADMISSION_TOOL}"},
}


def admission_owner(admission: dict) -> str:
    """The ADMISSION_KINDS kind of the tree that judged: the record's "owner", "amd-tracking" when it has none."""
    return admission.get("owner", "amd-tracking")


def admission_tree(tree: Path, kv_table: Path | None = None) -> dict:
    """--admission-from: the record of the tree whose gpu_admission.py re-judges (whichever ADMISSION_KINDS file it
    holds; refused when it holds both or neither): the tree, its HEAD commit, the tool and its SHA-256; refused when
    the file differs from that commit (uncommitted changes). A toolkit tree's record adds "owner": "toolkit" and the
    tool's path in the tree ("relative"); an amd-tracking tree's has neither key. ``kv_table``
    (--admission-kv-table) adds "kv_table": its path and SHA-256, which rejudge() passes on."""
    tree = tree.resolve()
    found = {owner: kind["tool"] for owner, kind in ADMISSION_KINDS.items() if (tree / kind["tool"]).is_file()}
    if not found:
        raise SystemExit(f"--admission-from {tree}: no {ADMISSION_TOOL} (amd-tracking) or "
                         f"{TOOLKIT_ADMISSION_TOOL} (toolkit)")
    if len(found) > 1:
        raise SystemExit(f"--admission-from {tree}: holds both {ADMISSION_TOOL} (amd-tracking) and "
                         f"{TOOLKIT_ADMISSION_TOOL} (toolkit); name a tree with one")
    ((owner, rel),) = found.items()
    tool = tree / rel
    head = git(tree, "rev-parse", "HEAD")
    if head.returncode != 0:  # a `git archive` extraction: no commit to record or to compare the tool with
        raise SystemExit(f"--admission-from {tree}: not a git checkout ({head.stderr.strip()[-200:]}); the record "
                         f"names the tree's commit, so check it out instead of extracting it: "
                         f"git clone --no-checkout <repository> DIR && git -C DIR checkout --detach <commit>")
    commit = head.stdout.strip()
    dirty = git(tree, "status", "--porcelain", "--", str(rel), check=True).stdout.strip()
    if dirty:
        raise SystemExit(f"--admission-from {tree}: {rel} has uncommitted changes ({dirty})")
    out = {"tree": str(tree), "commit": commit, "tool": str(tool),
           "sha256": sha256_file(tool)}
    if owner != "amd-tracking":
        out.update(owner=owner, relative=str(rel))
    if kv_table is not None:
        table = kv_table.resolve()
        out["kv_table"] = {"path": str(table), "sha256": sha256_file(table)}
    return out


def rejudge(admission: dict, directory: Path, name: str, samples: Path | None = None) -> dict:
    """The point's measurement window and point verdict re-derived by the tree's ``gpu_admission.py rejudge``
    (the owner of the admissibility and sampler-gap rules; never re-implemented here): the stored and the
    re-judged window admissibility, the gaps with their lengths, the gap rule's failed conditions, the point
    verdict, the judging commit (under the tree kind's commit_key: "amd_tracking_commit" or "toolkit_commit"), and
    "reasons" (empty when the re-judged point is admissible). ``samples`` (--samples): the window's samples.jsonl
    sealed outside the point, passed as rejudge --samples NAME=FILE and recorded with its SHA-256 as "samples_file";
    the record's "kv_table" (--admission-kv-table) is passed as rejudge --kv-table FILE."""
    extra = ["--samples", f"{name}={samples}"] if samples is not None else []
    if admission.get("kv_table"):  # --admission-kv-table
        extra += ["--kv-table", admission["kv_table"]["path"]]
    run = subprocess.run([sys.executable, "-B", admission["tool"], "rejudge", "--rule-only",
                          "--point", str(directory), "--measure", name, *extra],
                         capture_output=True, text=True, check=False)
    if run.returncode not in (0, 3):
        raise SystemExit(f"{directory}: gpu_admission.py rejudge failed ({run.returncode}): {run.stderr.strip()}")
    doc = json.loads(run.stdout)
    window = doc["windows"][name]
    point = doc["points"][name]
    rule = window.get("gap_rule") or {}
    stored = window.get("rejudged") or {}
    gaps = [{"start_utc": g.get("start_utc"), "end_utc": g.get("end_utc"), "gap_s": g.get("gap_s")}
            for g in rule.get("gaps", [])]
    kind = ADMISSION_KINDS[admission_owner(admission)]
    out = {kind["commit_key"]: admission["commit"], "tool_sha256": admission["sha256"],
           "source": stored.get("from"),
           "stored_verdict_sha256": stored.get("stored_verdict_sha256"),
           "window_stored_admissible": stored.get("stored_admissible"),
           "window_admissible": window.get("admissible"), "gaps": gaps,
           "gaps_tolerated": bool(gaps) and bool(window.get("admissible")),
           "gap_rule_failed": rule.get("failed", []),
           "point_admissible": point.get("admissible"), "point_basis": point.get("basis"), "reasons": []}
    if samples is not None:
        out["samples_file"] = {"file": Path(samples).name, "path": str(samples), "sha256": sha256_file(samples)}
    if point.get("admissible") is not True:
        why = point.get("basis") or "-"
        if rule.get("failed"):
            unchecked = [n for n in rule["failed"] if (rule.get("conditions", {}).get(n) or {}).get("unchecked")]
            why += "; sampler-gap rule failed: " + ", ".join(rule["failed"]) + (
                f" ({', '.join(unchecked)} unchecked: the window's samples were not kept)" if unchecked else "")
        out["reasons"].append(f"re-judged point verdict inadmissible ({why}; {kind['judge']} at "
                              f"{admission['commit']})")
    return out


def stored_point_reason(point: dict, name: str) -> str:
    """The reason run.json's inadmissible point verdict gives (without --admission-from): each failed measurement
    window with its violation kinds and counts ("measurement window inadmissible: sampler-gap ×2"; a window other
    than the repetition's own measure by name), then the verdict's basis in parentheses; "point verdict
    inadmissible (<basis>)" when no measurement window failed (the load window or another condition did, or the
    verdict records no measurement_windows)."""
    basis = point.get("basis")
    failed = [(window, m.get("kinds") or {}) for window, m in (point.get("measurement_windows") or {}).items()
              if isinstance(m, dict) and m.get("admissible") is False]
    if not failed:
        return f"point verdict inadmissible ({basis})"
    parts = [("measurement window" + ("" if window == name else f" {window}") + " inadmissible: "
              + (", ".join(f"{kind} ×{n}" for kind, n in kinds.items()) or "no violation recorded"))
             for window, kinds in failed]
    return "; ".join(parts) + f" ({basis})"


def record_reasons(record, rejudged: dict) -> list[str]:
    """With --admission-from the measurement record's own admissibility (the stored window verdict's) is
    replaced by the re-judged one; the record still has to embed the kept verdict and cover the window's GPUs."""
    if not isinstance(record, dict):
        return []
    entry = record.get("admission") or {}
    reasons = []
    if entry.get("uncovered_gpus"):
        reasons.append(f"measurement record: GPUs {entry['uncovered_gpus']} outside the window")
    if entry.get("sha256") and entry["sha256"] != rejudged.get("stored_verdict_sha256"):
        reasons.append("measurement record embeds a different admission verdict than the kept verdict.json")
    return reasons


def equivalence(kind: str, repo: Path, first: str, second: str, additions: bool = False) -> dict:
    """--equivalent-tokenspeed / --equivalent-amd-tracking: commits FIRST and SECOND of REPO pool into one
    group when `git diff --name-only FIRST SECOND` lists only documentation (*.md); refused otherwise.
    With ADDITIONS (--equivalent-*-additions) a path SECOND adds (a new configuration, a new test) is accepted
    too: no file that existed at FIRST is modified, deleted or renamed except documentation, so nothing a
    repetition at FIRST ran has changed (`git diff --name-status --no-renames`)."""
    option = f"--equivalent-{kind}{'-additions' if additions else ''}"
    for commit in (first, second):
        resolved = git(repo, "rev-parse", "--verify", "--quiet", f"{commit}^{{commit}}").stdout.strip()
        if resolved != commit:
            raise SystemExit(f"{option}: {commit} is not a full commit hash of {repo}")
    diff = git(repo, "diff", "--name-status", "--no-renames", first, second)
    if diff.returncode:
        raise SystemExit(f"{option}: git diff failed in {repo}: {diff.stderr.strip()}")
    changes = [line.split("\t", 1) for line in diff.stdout.splitlines() if line]
    files = [path for _, path in changes]
    added = [path for status, path in changes if status == "A" and not path.endswith(".md")]
    other = [path for status, path in changes if not path.endswith(".md") and not (additions and status == "A")]
    if other:
        what = "modifies or deletes" if additions else "changes"
        raise SystemExit(f"{option}: refused, {first}..{second} {what} non-documentation paths: " + ", ".join(other))
    rule = ("git diff --name-status adds paths or changes only *.md paths" if additions
            else "git diff --name-only lists only *.md paths")
    return {"kind": kind, "repository": str(repo), "commits": [first, second], "files": files,
            "added": added, "rule": rule}


def commit_aliases(equivalences: list[dict]) -> dict[str, dict[str, str]]:
    """{GROUP_KEY field: {commit: pooled label}}: each set of equivalent commits (chained pairs joined) gets
    one label, its commits joined by '+' in the order named."""
    field = {"tokenspeed": "tokenspeed_commit", "amd-tracking": "amd_tracking_commit"}
    out: dict[str, dict[str, str]] = {}
    for kind in field:
        sets: list[list[str]] = []
        for eq in equivalences:
            if eq["kind"] != kind:
                continue
            joined = [s for s in sets if set(s) & set(eq["commits"])]
            merged = [c for s in joined for c in s]
            merged += [c for c in eq["commits"] if c not in merged]
            sets = [s for s in sets if s not in joined] + [merged]
        out[field[kind]] = {c: "+".join(s) for s in sets for c in s}
    return {k: v for k, v in out.items() if v}


BENCHMARK_COMMAND = Path("aiperf") / "benchmark_command.txt"


def configured_benchmark_duration(directory: Path) -> float | None:
    """The --benchmark-duration (s) of the ``agentx profile`` argv InferenceX ran for the point.

    InferenceX's aggregate does not record it: infx/bench/agentic/run.py writes the argv of
    replay.replay_argv (``--benchmark-duration`` = ReplayConfig.duration, DURATION or the fast mode's
    1200) to the result directory's benchmark_command.txt, which keep_point.sh keeps as
    aiperf/benchmark_command.txt. None when the file or the option is absent or not a number."""
    path = directory / BENCHMARK_COMMAND
    if not path.is_file():
        return None
    words = shlex.split(path.read_text())
    value = None
    for i, word in enumerate(words):
        if word == "--benchmark-duration" and i + 1 < len(words):
            value = words[i + 1]
        elif word.startswith("--benchmark-duration="):
            value = word.partition("=")[2]
    try:
        return float(value) if value is not None else None
    except ValueError:
        return None


WARMUP_OPTION = "--warmup-requests-per-lane"


def configured_warmup_per_lane(directory: Path) -> str | None:
    """The --warmup-requests-per-lane of the ``agentx profile`` argv InferenceX ran (aiperf/benchmark_command.txt):
    None when the argv has none (the agentx preset's warmup, the scenario's) or there is no file; "1" is InferenceX's
    fast mode (replay.py: AIPERF_EXPERIMENTAL_FAST=1 adds it with a 1200 s profile)."""
    path = directory / BENCHMARK_COMMAND
    if not path.is_file():
        return None
    words = shlex.split(path.read_text())
    value = None
    for i, word in enumerate(words):
        if word == WARMUP_OPTION and i + 1 < len(words):
            value = words[i + 1]
        elif word.startswith(WARMUP_OPTION + "="):
            value = word.partition("=")[2]
    return value


FAST_WARMUP_LABEL = "infx-fast"  # the toolkit's manage_server.py: run.json "points"[]."warmup" of a fast-warmup point
FAST_WARMUP_PER_LANE = "1"  # InferenceX's fast mode (replay.py) passes --warmup-requests-per-lane 1


# the toolkit's manage_server.py --warmup-requests-measure NAME=N: run.json "points"[]."warmup" "per-lane-N"
PER_LANE_WARMUP_LABEL = re.compile(r"per-lane-([1-9][0-9]*)")


def point_warmup_per_lane(directory: Path, run: dict | None, name: str) -> str | None:
    """The repetition's declared warmup per lane: configured_warmup_per_lane() of its agentx argv; without that argv
    file, FAST_WARMUP_PER_LANE when run.json's point entry for ``name`` has "warmup" FAST_WARMUP_LABEL, N when it has
    "warmup" "per-lane-N" (PER_LANE_WARMUP_LABEL); else None (the scenario's warmup)."""
    if (directory / BENCHMARK_COMMAND).is_file():
        return configured_warmup_per_lane(directory)
    point = next((p for p in (run or {}).get("points") or [] if p.get("measure") == name), None) or {}
    if point.get("warmup") == FAST_WARMUP_LABEL:
        return FAST_WARMUP_PER_LANE
    per_lane = PER_LANE_WARMUP_LABEL.fullmatch(str(point.get("warmup") or ""))
    return per_lane.group(1) if per_lane else None


def warmup_reasons(per_lane: str | None) -> list[str]:
    """Why a repetition's warmup is not the scenario's: its argv set --warmup-requests-per-lane."""
    if per_lane is None:
        return []
    fast = " (InferenceX's fast mode)" if per_lane == FAST_WARMUP_PER_LANE else ""
    return [f"warmup {WARMUP_OPTION} {per_lane}{fast}, not the scenario's (the agentx preset's) warmup"]


def duration_reasons(configured, measured, min_benchmark_duration_s: float) -> list[str]:
    """Why a repetition's duration does not meet the scenario: the configured AgentX profile duration
    must reach min_benchmark_duration_s. The measured duration_seconds (AIPerf: first request start to
    last profiled request end; requests in flight at the window's end are cancelled) is not gated, as
    InferenceX's own published rows of the same profile fall on both sides of it; it only has to be
    present."""
    reasons = []
    if not isinstance(configured, (int, float)):
        reasons.append(f"no configured --benchmark-duration ({BENCHMARK_COMMAND} absent or without it)")
    elif configured < min_benchmark_duration_s:
        reasons.append(f"configured --benchmark-duration {configured:g} s < {min_benchmark_duration_s:g} s "
                       "(not the scenario's AgentX profile)")
    if not isinstance(measured, (int, float)):
        reasons.append(f"no measured duration_seconds ({measured!r})")
    return reasons


def repetition(directory: Path, aggregate: Path, min_benchmark_duration_s: float, dataset: str,
               failed: dict | None = None, admission: dict | None = None,
               samples: dict[str, Path] | None = None, cuts: list[float] | None = None,
               engine_point: bool = False) -> dict:
    """One measured point: its metrics (InferenceX's definitions) and admissibility with reasons; a
    failed.json (keep_point.sh --failed) beside the aggregate makes it inadmissible, its reason first. A failed
    point's repetition, or one whose aggregate has no per-GPU throughput (an AgentX client that profiled no
    request writes request_metrics.throughput = {}), has every POSITION_METRICS value absent (None), the missing
    throughput a reason of its own. ``samples`` ({measure: file}, --samples) goes to rejudge; ``cuts`` (--profile-cut-s) adds "profile_cut";
    ``engine_point`` (--engine-point) waives the absent TokenSpeed source check of an ENGINE_POINT_FRAMEWORKS
    aggregate and adds "framework", "requests" and "server_gpu_cache_hit_rate" (ENGINE_POINT_METRICS)."""
    from infx.bench_serving.benchmark_outcome import MAX_FAILURE_RATE
    from infx.klaud.reporting import request_counts, request_error_rate, values
    from infx.results.published_metrics import interactivity

    agg = json.loads(aggregate.read_text())
    name = measure_name(aggregate)
    run = read_json(directory / "run.json")
    request = agg["request_metrics"]
    latency = request.get("latency") or {}
    flat = {f"{stat}_{metric}": v for metric, stats in latency.items() for stat, v in stats.items()}
    shaped = {"benchmark_type": "agentic_traces", "metrics": flat}
    per_gpu = isinstance((request.get("throughput") or {}).get("per_gpu"), dict)  # values() needs it
    measured_values = per_gpu and failed is None
    v = values(agg) if measured_values else None
    accept = read_json(aggregate.with_name(aggregate.name[:-len(".json")] + ".acceptance.json")) or {}
    ms = lambda x: x * 1000 if isinstance(x, (int, float)) else None
    duration = (request.get("throughput") or {}).get("duration_seconds")
    configured = configured_benchmark_duration(directory)
    errors, total = request_counts(agg)
    rate = request_error_rate(agg)
    reasons = [] if failed is None else [failed_reason(failed)]
    if not per_gpu:
        reasons.append("aggregate has no per-GPU throughput (request_metrics.throughput.per_gpu)")
    if run is None:
        reasons.append("no run.json")
    else:
        if run.get("status") != "ok":
            reasons.append(f"run status {run.get('status')!r}")
        check = run.get("tokenspeed_source_check") or {}
        # --engine-point: a reference engine's run (toolkit serving/manage_server.py --recipe-root) starts no
        # TokenSpeed, so its run.json has no TokenSpeed source check to fail
        waived = engine_point and agg.get("framework") in ENGINE_POINT_FRAMEWORKS and not check
        if check.get("status") != "ok" and not waived:
            reasons.append(f"tokenspeed_source_check {check.get('status')!r}")
        point = next((p for p in run.get("points") or [] if p.get("measure") == name), None)
        if admission is None:  # with --admission-from the re-judged point verdict below replaces it
            if point is None:
                reasons.append(f"run.json has no point verdict for {name}")
            elif point.get("admissible") is not True:
                reasons.append(stored_point_reason(point, name))
    measured = read_json(directory / "measure" / name / "record.json")  # the measurement record
    rejudged = None
    if admission is not None:
        rejudged = rejudge(admission, directory, name, (samples or {}).get(name))
        reasons += rejudged.pop("reasons")
        reasons += record_reasons(measured, rejudged)
    elif isinstance(measured, dict) and measured.get("admissible") is False:
        reasons.append("measurement record inadmissible")
    if rate is None:
        reasons.append("no request error count")
    elif rate > MAX_FAILURE_RATE:
        reasons.append(f"request error rate {rate:.3%} > {MAX_FAILURE_RATE:.0%}")
    duration_only = duration_reasons(configured, duration, min_benchmark_duration_s)
    warmup = point_warmup_per_lane(directory, run, name)
    screen_eligible = not reasons and warmup is None  # a fast-warmup screen belongs to agentx_probe.py
    reasons += duration_only + warmup_reasons(warmup)
    if (agg.get("dataset") or {}).get("hf_dataset_name") != dataset:
        reasons.append(f"dataset {(agg.get('dataset') or {}).get('hf_dataset_name')!r} is not {dataset!r}")
        screen_eligible = False
    config = point_config(directory, run) + (f"+warmup{warmup}" if warmup is not None else "")
    metric_values = {
        "output_tput_per_gpu": v.output_tps_gpu, "tput_per_gpu": v.total_tps_gpu,
        "intvty_p90": interactivity(shaped, "p90"), "intvty_median": interactivity(shaped, "p50"),
        "ttft_p90_s": (latency.get("ttft") or {}).get("p90"),
        "ttft_median_s": (latency.get("ttft") or {}).get("p50"),
        "itl_p90_ms": ms((latency.get("itl") or {}).get("p90")),
        "itl_median_ms": ms((latency.get("itl") or {}).get("p50")),
        "acceptance_length": accept.get("acceptance_length"),
    } if measured_values else {}
    record = repetition_record(directory, aggregate.name, name, config,
                             agg.get("num_gpus"), agg.get("conc"), reasons, {
        **metric_values,
        "benchmark_duration_s": configured, "duration_s": duration, "request_errors": errors,
        "requests_profiled_total": total, "request_error_rate": rate,
        "requests_total": (agg.get("request_accounting") or {}).get("records_total"),
        "requests_profiled": (agg.get("request_accounting") or {}).get("records_profiled"),
        "requests_warmup": (agg.get("request_accounting") or {}).get("records_warmup_dropped"),
    }, run, rejudged)
    if cuts:
        record["profile_cut"] = {"screen_eligible": screen_eligible,
                                 **profile_cut(directory, agg.get("num_gpus"), cuts)}
    if engine_point:
        record["framework"] = agg.get("framework")
        server = agg.get("server_metrics") or {}
        record["requests"] = (server.get("tokens") or {}).get("requests_completed")
        record["server_gpu_cache_hit_rate"] = (server.get("cache") or {}).get("gpu_cache_hit_rate")
    return record


PROFILE_EXPORT = Path("aiperf") / "profile_export.jsonl"
CUT_METRICS = [m for m in POSITION_METRICS if m[0] in (
    "output_tput_per_gpu", "tput_per_gpu", "intvty_p90", "intvty_median", "ttft_p90_s", "ttft_median_s")]


def cut_key(seconds: float) -> str:
    return f"{seconds:g}"


def profile_cut(directory: Path, num_gpus, cuts: list[float]) -> dict:
    """--profile-cut-s: InferenceX's metrics over the profiling records (load_records_with_accounting) of the
    point's aiperf/profile_export.jsonl whose request_end_ns <= t0 + S, t0 the earliest credit_issued_ns,
    for each S in ``cuts``; a screen, never admissible. {"export", "export_sha256", "t0_ns", "cuts": {S: {...}}}
    or {"export": None, "reason"} without an export."""
    from infx.results.agentic.artifacts import load_records_with_accounting
    from infx.results.agentic.request_metrics import compute_latency_stats, compute_throughput_stats
    from infx.results.published_metrics import interactivity

    path = directory / PROFILE_EXPORT
    if not path.is_file():
        return {"export": None, "reason": f"no {PROFILE_EXPORT}"}
    records, _ = load_records_with_accounting(path)
    issued = [int(r["metadata"]["credit_issued_ns"]) for r in records
              if (r.get("metadata") or {}).get("credit_issued_ns") is not None]
    if not issued or not num_gpus:
        return {"export": str(path), "reason": "no credit_issued_ns in the profiling records or no num_gpus"}
    t0 = min(issued)
    out = {"export": str(path), "export_sha256": sha256_file(path), "t0_ns": t0,
           "cuts": {}}
    for seconds in cuts:
        kept = [r for r in records if (r.get("metadata") or {}).get("request_end_ns") is not None
                and int(r["metadata"]["request_end_ns"]) <= t0 + seconds * 1e9]
        flat, _ = compute_latency_stats(kept)
        tput, _ = compute_throughput_stats(kept)
        shaped = {"benchmark_type": "agentic_traces", "metrics": flat}
        per_gpu = lambda k: tput[k] / num_gpus if k in tput else None  # noqa: E731
        out["cuts"][cut_key(seconds)] = {
            "requests": len(kept), "duration_s": tput.get("duration_seconds"),
            "output_tput_per_gpu": per_gpu("output_tput_tps"), "tput_per_gpu": per_gpu("total_tput_tps"),
            "intvty_p90": interactivity(shaped, "p90"), "intvty_median": interactivity(shaped, "p50"),
            "ttft_p90_s": flat.get("p90_ttft"), "ttft_median_s": flat.get("p50_ttft")}
    return out


def profile_cut_groups(groups: list[dict], reps: list[dict], rc, cuts: list[float],
                       aliases: dict[str, dict[str, str]] | None = None, over: str | None = None) -> dict:
    """--profile-cut-s per position group: over its screen-eligible repetitions with an export, the median and
    [min, max] of each CUT_METRICS metric at each cut and of the same repetitions' full aggregates ("full");
    with several groups, each other group's ratio of medians over the baseline group's (``over``: the group whose
    TokenSpeed or amd-tracking commit label is this, --profile-cut-over; default the first) per cut and in full, and
    the cut ratio's difference from the full ratio in points (100 x (cut - full)). range_compare arithmetic."""
    aliases = aliases or {}
    metrics = [m for m, _, _ in CUT_METRICS] + ["requests"]
    keys = [cut_key(c) for c in cuts]
    out = {"rule": "screen cut: never admissible, never a verdict", "cuts_s": keys, "groups": [], "ratios": []}
    for g in groups:
        label = tuple(g[k] for k in GROUP_KEY)
        members = [r for r in reps if group_label(r, aliases) == label
                   and (r.get("profile_cut") or {}).get("cuts") and r["profile_cut"]["screen_eligible"]]
        summary = {}
        for key in ["full"] + keys:
            rows = [{**({**r, "requests": r.get("requests_profiled")} if key == "full" else r["profile_cut"]["cuts"][key]),
                     "_": 0} for r in members]
            srow = (rc.summarize(rows, ["_"], metrics) or [{}])[0] if rows else {}
            summary[key] = {m: stat_dict(rc.stat(srow, m)) if srow else None for m in metrics}
        out["groups"].append({**dict(zip(GROUP_KEY, label)), "n": len(members),
                              "points": [{k: r[k] for k in ("point", "point_sha256sums")} for r in members], "summary": summary})
    base = out["groups"][0] if out["groups"] else None
    if over is not None:
        base = next((g for g in out["groups"] if over in (g["tokenspeed_commit"], g["amd_tracking_commit"])), None)
        if base is None:
            raise SystemExit(f"--profile-cut-over {over}: no group has this TokenSpeed or amd-tracking commit label")
    for g in [g for g in out["groups"] if g is not base]:
        ratio = {}
        for key in ["full"] + keys:
            ratio[key] = {}
            for m, _, _ in CUT_METRICS:
                a, b = g["summary"][key][m], base["summary"][key][m]
                ratio[key][m] = (rc.compare(tuple(a.values()), tuple(b.values()))["ratio"]
                                 if a and b and b["median"] else None)
        diff = {key: {m: (100 * (ratio[key][m] - ratio["full"][m])
                          if ratio[key][m] is not None and ratio["full"][m] is not None else None)
                      for m, _, _ in CUT_METRICS} for key in keys}
        out["ratios"].append({"group": {k: g[k] for k in GROUP_KEY}, "over": {k: base[k] for k in GROUP_KEY},
                              "ratio": ratio, "points_from_full": diff})
    return out


def profile_cut_markdown(cut: dict, reps: list[dict]) -> str:
    """The "Screen cuts" section of positioning.md (--profile-cut-s)."""
    lines = ["### Screen cuts (--profile-cut-s): a screen, never admissible, never a verdict", "",
             "InferenceX's metrics recomputed over the requests an AgentX profile of S seconds would have kept: the "
             "profiling records of aiperf/profile_export.jsonl (infx.results.agentic.artifacts."
             "load_records_with_accounting) with request_end_ns <= t0 + S, t0 the earliest credit_issued_ns; "
             "compute_latency_stats, compute_throughput_stats (/ num_gpus) and published_metrics.interactivity. "
             "Groups summarize their screen-eligible repetitions (admissible, or inadmissible only by the "
             "configured-duration rule); \"full\" is the same repetitions' aggregates.", ""]
    head = ["cut s", "requests"] + [lab for _, lab, _ in CUT_METRICS]
    for g in cut["groups"]:
        lines += [f"#### {group_heading(g)}: {g['n']} screen-eligible repetitions", "",
                  "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for key in ["full"] + cut["cuts_s"]:
            s = g["summary"][key]
            lines.append(f"| {key} | {stat_cell(s['requests'], 0) if s else '-'} | "
                         + " | ".join(stat_cell(s[m], d) if s else "-" for m, _, d in CUT_METRICS) + " |")
        lines.append("")
    for r in cut["ratios"]:
        lines += [f"#### Same-cut ratio of medians: {group_heading(r['group'])} over {group_heading(r['over'])} "
                  "(in parentheses: points from the full-run ratio)", "",
                  "| cut s | " + " | ".join(lab for _, lab, _ in CUT_METRICS) + " |",
                  "|" + "---|" * (1 + len(CUT_METRICS))]
        for key in ["full"] + cut["cuts_s"]:
            cells = []
            for m, _, _ in CUT_METRICS:
                v = r["ratio"][key][m]
                d = None if key == "full" else r["points_from_full"][key][m]
                cells.append("-" if v is None else f"{v:.3f}" + ("" if d is None else f" ({d:+.1f} pt)"))
            lines.append(f"| {key} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["#### Screen cuts per repetition", "",
              "| point | measure | screen-eligible | export sha256 | cut s | requests | "
              + " | ".join(lab for _, lab, _ in CUT_METRICS) + " |", "|" + "---|" * (6 + len(CUT_METRICS))]
    for r in reps:
        pc = r.get("profile_cut")
        if pc is None:
            continue
        if not pc.get("cuts"):
            lines.append(f"| {point_cell(r)} | {r['measure']} | - | {pc.get('reason')} | - | - | "
                         + " | ".join("-" for _ in CUT_METRICS) + " |")
            continue
        for key, c in pc["cuts"].items():
            lines.append(f"| {point_cell(r)} | {r['measure']} | {'yes' if pc['screen_eligible'] else 'no'} | "
                         f"{pc['export_sha256']} | {key} | {c['requests']} | "
                         + " | ".join(num(c[m], d) for m, _, d in CUT_METRICS) + " |")
    return "\n".join(lines) + "\n"


def failed_reason(failed: dict) -> str:
    """The reason a point kept with keep_point.sh --failed gives (its failed.json)."""
    reason = f"failed point: {failed.get('reason') or 'no reason given'}"
    if failed.get("run_status") is not None:
        reason += f" (run status {failed['run_status']!r})"
    return reason


def failed_repetition(directory: Path, failed: dict) -> dict:
    """A point kept with keep_point.sh --failed and no aggregate: a repetition that is not admissible, with
    the reason, its GPUs and concurrency from the emitted job's .emit.json when the point holds one."""
    name = failed.get("measure") or directory.name
    run = read_json(directory / "run.json")
    gpus = conc = None
    for meta in emits(directory):
        gpus = meta.get("gpu_count", gpus)
        client = next((c for c in meta.get("clients") or [] if c.get("name") == name), None)
        value = ((client or {}).get("env") or {}).get("CONC")
        conc = int(value) if isinstance(value, str) and value.isdigit() else conc
    reasons = [failed_reason(failed)]
    if failed.get("missing"):
        reasons.append("absent: " + ", ".join(failed["missing"]))
    return repetition_record(directory, None, name, point_config(directory, run), gpus, conc, reasons, {}, run)


def point_repetitions(directory: Path, min_benchmark_duration_s: float, dataset: str,
                      admission: dict | None = None, samples: dict[str, Path] | None = None,
                      cuts: list[float] | None = None, engine_point: bool = False) -> list[dict]:
    """The repetitions of one --point directory: one per aggregate, or the failed point alone when
    keep_point.sh --failed kept it without one."""
    aggregates = point_aggregates(directory)
    failed = read_json(directory / "failed.json")  # keep_point.sh --failed
    if not isinstance(failed, dict):
        failed = None
    if not aggregates and failed is None:
        raise SystemExit(f"{directory}: no InferenceX AgentX aggregate (*.json with request_metrics) "
                         "and no failed.json (keep_point.sh --failed)")
    if not aggregates:
        return [failed_repetition(directory, failed)]
    return [repetition(directory, a, min_benchmark_duration_s, dataset, failed, admission, samples, cuts,
                       engine_point) for a in aggregates]


def versus(rc, stat: tuple, value) -> dict:
    """range_compare.compare of a (median, min, max) stat against one reference value: "ratio" (median / value) and
    the disjoint-range "verdict"."""
    return rc.compare(stat, (value,) * 3)


def axis_verdict(rc, stat: tuple, value) -> str:
    """versus()'s verdict: 'higher' (min > value), 'lower' (max < value) or 'overlap'. Both --position's verdict()
    and --curve's judge_point()."""
    return versus(rc, stat, value)["verdict"]


def verdict(rc, n: int, tput, intvty, ref_tput, ref_intvty, min_reps: int) -> str:
    """--position's same-cell rule (a point beside the reference rows at its own GPU count and concurrency) on
    (throughput, P90 interactivity), each a range_compare stat (median, min, max) over the admissible repetitions.
    --curve applies the curve rule instead (CURVE_RULE).

    matches: the range's max reaches the reference on both axes; beats: the range's min is above
    the reference on one axis and the other axis's range is not entirely below it (axis_verdict
    'higher' and not 'lower'); else behind. Fewer than min_reps admissible
    repetitions: 'positioned (n=K)'."""
    if n < min_reps:
        return f"positioned (n={n})"
    if not tput or not intvty or ref_tput is None or ref_intvty is None:
        return "no data"
    t = axis_verdict(rc, tput, ref_tput)
    i = axis_verdict(rc, intvty, ref_intvty)
    if (t == "higher" and i != "lower") or (i == "higher" and t != "lower"):
        return "beats"
    if t != "lower" and i != "lower":
        return "matches"
    return "behind"


def position(reference: dict, reps: list[dict], rc, min_reps: int,
             aliases: dict[str, dict[str, str]] | None = None) -> list[dict]:
    """One entry per (config, GPUs, concurrency, TokenSpeed commit, amd-tracking commit): summary over
    admissible repetitions and, per reference row at the same GPU count and concurrency, values, ratios
    and the two verdicts. ``aliases`` ({GROUP_KEY field: {commit: label}}, commit_aliases) pools the
    repetitions of equivalent commits under one label."""
    metrics = [m for m, _, _ in POSITION_METRICS]
    groups: dict[tuple, list[dict]] = {}
    aliases = aliases or {}
    for r in reps:
        groups.setdefault(group_label(r, aliases), []).append(r)
    out = []
    for key in sorted(groups, key=lambda k: tuple(str(x) for x in k)):
        members = groups[key]
        good = [r for r in members if r["admissible"]]
        summary = rc.summarize([{**r, **dict(zip(GROUP_KEY, key))} for r in good], GROUP_KEY, metrics)
        srow = summary[0] if summary else {}
        n = len(good)
        stats = {m: rc.stat(srow, m) if srow else None for m in metrics}
        refs = []
        for row in rows_at(reference, key[1], key[2]):
            ratios = {m: row_versus(rc, stats[m], row, m) for m in metrics}
            refs.append({
                "id": row["id"], "engine": row["engine"], "layout": row["layout"],
                "values": {m: row.get(m) for m in metrics}, "ratios": ratios,
                "verdict_output": verdict(rc, n, stats["output_tput_per_gpu"], stats["intvty_p90"],
                                          row.get("output_tput_per_gpu"), row.get("intvty_p90"), min_reps),
                "verdict_total": verdict(rc, n, stats["tput_per_gpu"], stats["intvty_p90"],
                                         row.get("tput_per_gpu"), row.get("intvty_p90"), min_reps),
            })
        forced = {r.get("forced_acceptance_length") for r in (good or members)}
        out.append({**dict(zip(GROUP_KEY, key)), "n_admissible": n, "n_total": len(members),
                    "summary": {m: stat_dict(stats[m]) for m in metrics},
                    "forced_acceptance_length": sorted(forced, key=lambda v: (v is None, v or 0.0)),
                    "references": refs})
    return out


VERDICT_RANK = {"beats": 0, "matches": 1, "behind": 2}


def cell_group(group: dict, ref_id: str) -> dict:
    """One configuration point of a cell: its key, counts, summary and its ratios and verdicts against
    the reference row ``ref_id``."""
    ref = next((r for r in group["references"] if str(r["id"]) == ref_id), None) or {}
    return {**{k: group[k] for k in GROUP_KEY}, "n_admissible": group["n_admissible"],
            "n_total": group["n_total"], "summary": group["summary"],
            "forced_acceptance_length": group.get("forced_acceptance_length"),
            "ratios": {m: (v or {}).get("ratio") for m, v in (ref.get("ratios") or {}).items()},
            "verdict_output": ref.get("verdict_output"), "verdict_total": ref.get("verdict_total")}


def cells(groups: list[dict], reference: dict, min_reps: int, out_of_scope: dict[str, str] | None = None,
          pending: dict[tuple[int, int], str] | None = None) -> list[dict]:
    """One cell per reference row: the row beside TokenSpeed's best configuration point at its GPU count and
    concurrency, and every other configuration measured there.

    Best: among the groups with at least ``min_reps`` admissible repetitions, the one ahead on the match rule
    (beats, then matches, then behind against this row) and, at the same verdict, the highest median output
    throughput per GPU. A cell with no such group is incomplete: its best is the group with the most admissible
    repetitions (then the highest output), its reason "K of N admissible" or the --pending reason given for
    (GPUs, concurrency). A row named in ``out_of_scope`` (id -> reason) carries only that reason."""
    out_of_scope, pending = out_of_scope or {}, pending or {}
    out = []
    for row in sorted(reference["rows"], key=lambda r: (r.get("gpus") or 0, r.get("conc") or 0,
                                                         str(r.get("engine")), str(r.get("id")))):
        rid = str(row["id"])
        cell = {"reference": {"id": rid, "engine": row.get("engine"), "layout": row.get("layout"),
                              "gpus": row.get("gpus"), "conc": row.get("conc"),
                              "values": {m: row.get(m) for m, _, _ in POSITION_METRICS}}}
        if rid in out_of_scope:
            out.append({**cell, "status": "out of scope", "reason": out_of_scope[rid], "best": None, "others": []})
            continue
        at = [g for g in groups if g["gpus"] == row.get("gpus") and g["conc"] == row.get("conc")]

        def output(g):
            s = g["summary"].get("output_tput_per_gpu")
            return s["median"] if s else float("-inf")

        def rank(g):
            ref = next((r for r in g["references"] if str(r["id"]) == rid), {})
            return VERDICT_RANK.get(ref.get("verdict_output"), len(VERDICT_RANK))

        complete = [g for g in at if g["n_admissible"] >= min_reps]
        key = (row.get("gpus"), row.get("conc"))
        if complete:
            best, status = min(complete, key=lambda g: (rank(g), -output(g))), "complete"
            reason = f"{best['n_admissible']} of {best['n_total']} repetitions admissible"
        else:
            best = max(at, key=lambda g: (g["n_admissible"], output(g))) if at else None
            n = best["n_admissible"] if best else 0
            status = "pending this round" if key in pending else "incomplete"
            reason = (f"{pending[key]}; " if key in pending else "") + f"{n} of {min_reps} admissible"
        out.append({**cell, "status": status, "reason": reason,
                    "best": cell_group(best, rid) if best else None,
                    "others": [cell_group(g, rid) for g in at if g is not best]})
    return out


def commit_cell(commit: str | None) -> str:
    """A group's commit in cells.md: its first 8 characters, a pooled label (with '+') whole, '-' for none (an
    --engine-point run starts no TokenSpeed)."""
    return "-" if not commit else commit if "+" in commit else commit[:8]


def cells_markdown(table: list[dict], min_reps: int) -> str:
    """cells(): the cell table (each row beside its best configuration point) and the other configurations."""
    def med(s, digits):  # the median alone (stat_cell adds the range)
        return num((s or {}).get("median"), digits)

    def ts_cells(g):
        s, r = g["summary"], g["ratios"]
        return [g["config"], f"{commit_cell(g['tokenspeed_commit'])} / {commit_cell(g['amd_tracking_commit'])}",
                f"{g['n_admissible']} of {g['n_total']}",
                stat_cell(s["output_tput_per_gpu"], 1), stat_cell(s["tput_per_gpu"], 0),
                f"{stat_cell(s['intvty_p90'], 1)} / {med(s['intvty_median'], 1)}",
                f"{med(s['ttft_p90_s'], 3)} / {med(s['ttft_median_s'], 3)}",
                f"{med(s['itl_p90_ms'], 2)} / {med(s['itl_median_ms'], 2)}",
                f"{med(s['acceptance_length'], 2)} {forced_cell(g.get('forced_acceptance_length'))}",
                " / ".join(num(r.get(m), 3) for m in ("output_tput_per_gpu", "tput_per_gpu", "intvty_p90",
                                                       "ttft_p90_s", "itl_p90_ms"))]

    def ref_cells(c):
        ref, v = c["reference"], c["reference"]["values"]
        return [str(ref["gpus"]), str(ref["conc"]), ref["id"], str(ref["engine"]), str(ref["layout"]),
                num(v["output_tput_per_gpu"], 1), num(v["intvty_p90"], 1), num(v["ttft_p90_s"], 2),
                num(v["itl_p90_ms"], 2)]

    head = ["GPUs", "C", "ref id", "engine", "layout", "ref output/GPU", "ref P90 intvty", "ref TTFT P90 s",
            "ref ITL P90 ms", "TokenSpeed configuration", "TokenSpeed / amd-tracking", "n admissible",
            "output/GPU med [min, max]", "total/GPU med [min, max]", "P90 intvty med [min, max] / median intvty",
            "TTFT P90 / median s", "ITL P90 / median ms", "acceptance length",
            "ratio output / total / P90 intvty / TTFT P90 / ITL P90", "verdict (output; total)"]
    lines = ["### Cells: each reference row beside TokenSpeed's best configuration point", "",
             f"Best = among configuration points with {min_reps} admissible repetitions, the one ahead on the "
             "match rule, else the highest median output per GPU. Ratios are TokenSpeed median / reference.", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for c in table:
        if c["status"] == "out of scope":
            lines.append("| " + " | ".join(ref_cells(c) + ["out of scope: " + c["reason"]] + ["-"] * 10) + " |")
            continue
        g = c["best"]
        verdict = (f"{g['verdict_output']}; {g['verdict_total']}" if c["status"] == "complete" else
                   f"{c['status']} ({c['reason']})") if g else f"{c['status']} ({c['reason']})"
        lines.append("| " + " | ".join(ref_cells(c) + (ts_cells(g) if g else ["none"] + ["-"] * 9) + [verdict]) + " |")
    others = [(c, g) for c in table for g in c["others"]]
    lines += ["", "### Other configurations measured at each cell", ""]
    if not others:
        lines.append("None.")
    else:
        lines += ["| GPUs | C | ref id | " + " | ".join(head[9:]) + " |", "|" + "---|" * (3 + len(head) - 9)]
        for c, g in others:
            verdict = (f"{g['verdict_output']}; {g['verdict_total']}")
            lines.append("| " + " | ".join([str(c["reference"]["gpus"]), str(c["reference"]["conc"]),
                                            c["reference"]["id"]] + ts_cells(g) + [verdict]) + " |")
    return "\n".join(lines) + "\n"


# ---- the curve rule: matching on the curve, any layout ------------------------------------------------------

# The chart: Y = token throughput per GPU (total, tput_per_gpu), X = P90 interactivity; output throughput per GPU
# must hold beside them. (key, label, digits)
CURVE_AXES = [("tput_per_gpu", "total tok/s/GPU", 1), ("output_tput_per_gpu", "output tok/s/GPU", 2),
              ("intvty_p90", "P90 interactivity tok/s/user", 2)]
CURVE_X, CURVE_Y, CURVE_OUT = "intvty_p90", "tput_per_gpu", "output_tput_per_gpu"
# One configuration's curve: the group key without the concurrency (the same serving configuration, GPU count and
# code); its points at adjacent measured concurrencies form the segments.
CURVE_KEY = ["config", "gpus", "tokenspeed_commit", "amd_tracking_commit"]
CURVE_RULE = (
    "A point is one position() group (configuration, GPUs, concurrency, TokenSpeed and amd-tracking commits) with at "
    "least --min-repetitions admissible repetitions; its value on each axis is the median over them, its range "
    "[min, max]. Points of any configuration, GPU count and layout are compared with every target (per-GPU axes). "
    "matches (point): median total tok/s/GPU >= target's, median output tok/s/GPU >= target's and median P90 "
    "interactivity >= target's. matches (segment): two points of one configuration (same config, GPUs, TokenSpeed and "
    "amd-tracking commits) at adjacent measured concurrencies (consecutive in that configuration's sorted list of "
    "points); the target's P90 interactivity x lies within [min, max] of the two medians' interactivity, and at x the "
    "straight line between the two medians in the (P90 interactivity, total tok/s/GPU) plane is >= the target's total "
    "and the line in the (P90 interactivity, output tok/s/GPU) plane is >= the target's output (on or under both "
    "lines; equal interactivity at both ends: the larger end value). beats (points only): the point matches and on "
    "at least one chart axis (total tok/s/GPU or P90 interactivity) its whole [min, max] lies above the target's "
    "value (range_compare 'higher': min > target); 'not lower on the other' is the match's median >= target. behind "
    "otherwise. Verdict per target: beats if a point beats, else matches if a point or segment matches, else behind. "
    "need = the factor the worst axis falls short by: for a point max(target/median) over the three axes; for a "
    "segment whose interactivity span holds x, max(1, target/line(x)) over total and output (interactivity met by "
    "construction); a segment whose span does not hold x is not a candidate (its endpoints are). need <= 1 is a "
    "match. The holding point or segment is the candidate with the smallest need (a point before a segment at equal "
    "need): for beats among the beating points, for matches among the matching candidates (the most headroom), for "
    "behind the closest to matching. Distances: per axis point/target and target/point of the holding candidate's "
    "values (a segment: the line's values at x) and of the nearest single point.")


def curve_points(groups: list[dict], min_reps: int) -> tuple[list[dict], list[dict]]:
    """The groups that are curve points (>= min_reps admissible repetitions and a median on every CURVE_AXES axis),
    each with "values" {axis: {median, min, max}}, and the groups left out with the reason."""
    points, left = [], []
    for g in groups:
        head = {**{k: g[k] for k in GROUP_KEY}, "n_admissible": g["n_admissible"], "n_total": g["n_total"]}
        missing = [m for m, _, _ in CURVE_AXES if not (g["summary"].get(m) or {}).get("median")]
        if g["n_admissible"] < min_reps or missing:
            why = (f"{g['n_admissible']} of {min_reps} admissible repetitions" if g["n_admissible"] < min_reps
                   else "no median of " + ", ".join(missing))
            left.append({**head, "reason": why})
            continue
        points.append({**head, "values": {m: dict(g["summary"][m]) for m, _, _ in CURVE_AXES}})
    order = lambda p: (tuple(str(p[k]) for k in CURVE_KEY), p["conc"])  # noqa: E731
    return sorted(points, key=order), sorted(left, key=order)


def curve_segments(points: list[dict], families: dict[str, str] | None = None) -> list[dict]:
    """Each pair of points of one configuration (CURVE_KEY) at adjacent measured concurrencies, lower first.
    ``families`` (--curve-config) maps a configuration to the curve it is drawn on: its points key by that name,
    and such a segment lists its ends' configurations ("configs")."""
    families = families or {}
    by_config: dict[tuple, list[dict]] = {}
    for p in points:
        by_config.setdefault(tuple(families.get(p[k], p[k]) if k == "config" else p[k] for k in CURVE_KEY),
                             []).append(p)
    out = []
    for key in sorted(by_config, key=lambda k: tuple(str(x) for x in k)):
        line = sorted(by_config[key], key=lambda p: p["conc"])
        for a, b in zip(line, line[1:]):
            seg = {**dict(zip(CURVE_KEY, key)), "concs": [a["conc"], b["conc"]], "ends": [a, b]}
            if key[CURVE_KEY.index("config")] in families.values():
                seg["configs"] = [a["config"], b["config"]]
            out.append(seg)
    return out


# --curve-config: the server flags a configuration may set per concurrency and still be drawn on one curve with
# another (the slot cap and the CUDA-graph capture sizes that follow it, as InferenceX's own recipes set them per
# point), and the flags that only place the server (ports); each flag with every value up to the next "--" word.
CURVE_SLOT_FLAGS = ("--max-num-seqs", "--max-cudagraph-capture-size", "--cudagraph-capture-sizes")
CURVE_PORT_FLAGS = ("--port", "--metrics-port", "--dist-init-addr")


def parse_curve_configs(specs: list[str]) -> dict[str, str]:
    """--curve-config NAME=CONFIG,CONFIG[,...] -> {CONFIG: NAME}; a configuration in two curves is refused, and so is
    a NAME that is a configuration listed on another curve (curve_name_clashes)."""
    out: dict[str, str] = {}
    for spec in specs:
        name, _, configs = spec.partition("=")
        listed = [c for c in configs.split(",") if c]
        if not name or len(listed) < 2:
            raise SystemExit(f"--curve-config {spec}: give NAME=CONFIG,CONFIG[,...] (two or more configurations)")
        for c in listed:
            if c in out and out[c] != name:
                raise SystemExit(f"--curve-config: {c} is on curves {out[c]} and {name}")
            out[c] = name
    for name in sorted(set(out.values())):
        if out.get(name, name) != name:
            raise SystemExit(curve_name_clash(name, out[name]))
    return out


def curve_name_clash(name: str, other_curve: str | None = None) -> str:
    """The refusal of a --curve-config NAME that is also a configuration's name: curve_segments keys a curve's
    points by NAME and every other point by its configuration, so that configuration's points would join the curve
    without check_curve_configs' argv check."""
    where = f"listed on curve {other_curve}" if other_curve else "measured and not listed on that curve"
    return (f"--curve-config {name}: the curve name is also the configuration {name} ({where}); its points would "
            f"join curve {name} without the argv check. Name the curve differently, or list {name} on it")


def curve_name_clashes(families: dict[str, str], reps: list[dict]) -> None:
    """SystemExit when a --curve-config NAME equals a measured configuration that is not on curve NAME (a
    configuration may name its own curve: its points are checked as the curve's)."""
    measured = {r.get("config") for r in reps}
    for name in sorted(set(families.values())):
        if name in measured and families.get(name) != name:
            raise SystemExit(curve_name_clash(name, families.get(name)))


def curve_argv(directory: Path) -> dict | None:
    """A point's emitted server command for --curve-config: recipe and common-script SHA-256 and the argv
    without CURVE_SLOT_FLAGS and CURVE_PORT_FLAGS (each with its values); the slot flags' values apart."""
    for meta in emits(directory):
        ra = meta.get("recipe_argv") or {}
        if not ra.get("argv"):
            continue
        kept, slots, skip = [], {}, None
        for word in ra["argv"]:
            if word.startswith("--"):
                skip = word if word in CURVE_SLOT_FLAGS + CURVE_PORT_FLAGS else None
                if skip in CURVE_SLOT_FLAGS:
                    slots[skip] = []
                if skip is None:
                    kept.append(word)
            elif skip is None:
                kept.append(word)
            elif skip in CURVE_SLOT_FLAGS:
                slots[skip].append(word)
        return {"recipe_sha256": ra.get("recipe_sha256"), "common_sha256": ra.get("common_sha256"),
                "argv": kept, "slots": {k: " ".join(v) for k, v in slots.items()}}
    return None


def check_curve_configs(families: dict[str, str], reps: list[dict]) -> dict[str, dict]:
    """--curve-config: per curve, its configurations' slot settings; SystemExit when a repetition has no emitted
    argv or two repetitions on one curve differ in anything but the slot settings and ports."""
    curve_name_clashes(families, reps)
    out: dict[str, dict] = {}
    for name in sorted(set(families.values())):
        base, slots = None, {}
        for r in reps:
            if families.get(r.get("config")) != name:
                continue
            got = curve_argv(Path(r["dir"]))
            if got is None:
                raise SystemExit(f"--curve-config {name}: {r['point']} has no emitted server argv (*.emit.json "
                                 "recipe_argv)")
            slots.setdefault(r["config"], {})[str(r["conc"])] = got["slots"]
            same = {k: got[k] for k in ("recipe_sha256", "common_sha256", "argv")}
            if base is None:
                base = (r["point"], same)
            elif same != base[1]:
                diff = sorted(set(map(str, same["argv"])) ^ set(map(str, base[1]["argv"])))
                raise SystemExit(f"--curve-config {name}: {r['point']} and {base[0]} differ beyond the slot "
                                 f"settings and ports (recipe/common SHA-256 or argv words {diff})")
        out[name] = {"configs": sorted(c for c, n in families.items() if n == name), "slots": slots,
                     "allowed_to_differ": list(CURVE_SLOT_FLAGS + CURVE_PORT_FLAGS)}
    return out


def axis_ratios(values: dict, target: dict) -> dict:
    """{axis: {"value", "target", "point_over_target", "target_over_point"}} for CURVE_AXES."""
    out = {}
    for m, _, _ in CURVE_AXES:
        v, t = values[m], target[m]
        out[m] = {"value": v, "target": t, "point_over_target": v / t if t else None,
                  "target_over_point": t / v if v else None}
    return out


def judge_point(rc, point: dict, target: dict) -> dict:
    """One curve point against one target (CURVE_RULE): medians, ranges, per-axis axis_verdict (higher: min >
    target; lower: max < target; else overlap), matches, beats, need and the per-axis ratios."""
    ranges = {m: point["values"][m] for m, _, _ in CURVE_AXES}
    med = {m: r["median"] for m, r in ranges.items()}
    axis = {m: axis_verdict(rc, (r["median"], r["min"], r["max"]), target[m]) for m, r in ranges.items()}
    matches = all(med[m] >= target[m] for m, _, _ in CURVE_AXES)
    beats = matches and (axis[CURVE_Y] == "higher" or axis[CURVE_X] == "higher")
    need = max(target[m] / med[m] for m, _, _ in CURVE_AXES)
    return {"kind": "point", "key": {k: point[k] for k in GROUP_KEY}, "concs": [point["conc"]],
            "values": med, "ranges": ranges, "axis_verdicts": axis,
            "matches": matches, "beats": beats, "need": need, "ratios": axis_ratios(med, target)}


def judge_segment(segment: dict, target: dict) -> dict | None:
    """One segment against one target (CURVE_RULE): None when the target's P90 interactivity lies outside the two
    ends' median interactivity; else the lines' values at it, matches and need."""
    a, b = ({m: e["values"][m]["median"] for m, _, _ in CURVE_AXES} for e in segment["ends"])
    x = target[CURVE_X]
    if not min(a[CURVE_X], b[CURVE_X]) <= x <= max(a[CURVE_X], b[CURVE_X]):
        return None
    if a[CURVE_X] == b[CURVE_X]:
        at = {m: max(a[m], b[m]) for m in (CURVE_Y, CURVE_OUT)}
        fraction = None
    else:
        fraction = (x - a[CURVE_X]) / (b[CURVE_X] - a[CURVE_X])
        at = {m: a[m] + fraction * (b[m] - a[m]) for m in (CURVE_Y, CURVE_OUT)}
    values = {CURVE_X: x, **at}
    need = max([1.0] + [target[m] / at[m] if at[m] > 0 else float("inf") for m in (CURVE_Y, CURVE_OUT)])
    return {"kind": "segment", "key": {k: segment[k] for k in CURVE_KEY}, "concs": segment["concs"],
            "fraction": fraction, "values": values, "ends": [{"conc": e["conc"], "values": e["values"]}
                                                              for e in segment["ends"]],
            "matches": need <= 1.0, "beats": False, "need": need, "ratios": axis_ratios(values, target)}


def curve_target(rc, row: dict, points: list[dict], segments: list[dict], role: str) -> dict:
    """One reference row judged on the curve: verdict, holding candidate, the nearest point, every candidate."""
    target = {m: row.get(m) for m, _, _ in CURVE_AXES}
    head = {"id": str(row["id"]), "role": role, "engine": row.get("engine"), "layout": row.get("layout"),
            "gpus": row.get("gpus"), "conc": row.get("conc"), "target": target,
            "bound_commit": row.get("bound_commit"), "producer_commit": row.get("producer_commit"),
            "bind": row.get("bind")}
    if any(not isinstance(v, (int, float)) or v <= 0 for v in target.values()):
        return {**head, "verdict": "no data", "reason": "the reference row lacks an axis value", "holding": None,
                "nearest_point": None, "candidates": []}
    judged = [judge_point(rc, p, target) for p in points]
    judged += [j for s in segments if (j := judge_segment(s, target)) is not None]
    if not judged:
        return {**head, "verdict": "no data", "reason": "no curve point", "holding": None, "nearest_point": None,
                "candidates": []}
    order = lambda c: (c["need"], c["kind"] != "point", str(c["key"]), c["concs"])  # noqa: E731
    beating = [c for c in judged if c["beats"]]
    matching = [c for c in judged if c["matches"]]
    verdict, pool = (("beats", beating) if beating else ("matches", matching) if matching else ("behind", judged))
    holding = min(pool, key=order)
    nearest = min((c for c in judged if c["kind"] == "point"), key=order)
    return {**head, "verdict": verdict, "holding": holding, "nearest_point": nearest,
            "candidates": sorted(judged, key=order)}


def curve(rc, groups: list[dict], reps: list[dict], reference: dict, min_reps: int, targets: list[str],
          context: list[str], aliases: dict[str, dict[str, str]] | None = None,
          families: dict[str, str] | None = None) -> dict:
    """--curve: every reference row named by --target (all rows when none is named) and --context judged on the
    curve of every configuration's points (CURVE_RULE), with the repetitions each point rests on."""
    aliases = aliases or {}
    points, left = curve_points(groups, min_reps)
    curves = check_curve_configs(families, reps) if families else {}
    segments = curve_segments(points, families)
    rows = {str(r["id"]): r for r in reference["rows"]}
    unknown = [i for i in targets + context if i not in rows]
    if unknown:
        raise SystemExit(f"--target/--context: no reference row with id {', '.join(unknown)}")
    named = [(i, "target") for i in targets] + [(i, "context") for i in context if i not in targets]
    if not targets:
        named = [(str(r["id"]), "context" if str(r["id"]) in context else "target") for r in reference["rows"]]
    for p in points:
        label = tuple(p[k] for k in GROUP_KEY)
        p["repetitions"] = [{k: r.get(k) for k in ("point", "point_sha256sums", "measure", "admissible", "reasons",
                                                   *(m for m, _, _ in CURVE_AXES), "acceptance_length")}
                            for r in reps if group_label(r, aliases) == label]
    doc = {"rule": CURVE_RULE, "min_repetitions": min_reps, "points": points, "not_points": left,
           "segments": [{k: v for k, v in s.items() if k != "ends"} for s in segments],
           "targets": [curve_target(rc, rows[i], points, segments, role) for i, role in named]}
    if curves:
        doc["curve_configs"] = curves
    return doc


def curve_markdown(doc: dict) -> str:
    """curve.md: the verdict table, each target's distances, the points and segments with their repetitions."""
    def short(c):
        k = c["key"]
        concs = "-".join(str(x) for x in c["concs"])
        return (f"{c['kind']} {k['config']} {k['gpus']} GPUs C={concs} (TokenSpeed {k['tokenspeed_commit'] or '-'}, "
                f"amd-tracking {k['amd_tracking_commit'] or '-'})")

    def ratios(c):
        return " / ".join(f"{c['ratios'][m]['point_over_target']:.3f}" for m, _, _ in CURVE_AXES)

    def vals(c):
        if c["kind"] == "segment":
            return " / ".join(num(c["values"][m], d) for m, _, d in CURVE_AXES) + " (line at target's x)"
        return " / ".join(stat_cell(c["ranges"][m], d) for m, _, d in CURVE_AXES)

    lines = ["### Curve verdicts (standing orders: matching on the curve, any layout)", "", doc["rule"], "",
             "Axes in every triple: total tok/s/GPU / output tok/s/GPU / P90 interactivity (tok/s/user). "
             "Ratios are point / target.", "",
             "| target | role | engine | layout | GPUs | C | bound commit | target values | verdict | holding | "
             "holding values median [min, max] | ratio point/target | need |",
             "|" + "---|" * 13]
    for t in doc["targets"]:
        tv = " / ".join(num(t["target"][m], d) for m, _, d in CURVE_AXES)
        h = t["holding"]
        lines.append(f"| {t['id']} | {t['role']} | {t['engine']} | {t['layout']} | {t['gpus']} | {t['conc']} | "
                     f"{t['bound_commit'] or t['producer_commit'] or '-'} ({t['bind'] or '-'}) | {tv} | "
                     f"**{t['verdict']}** | " + (f"{short(h)} | {vals(h)} | {ratios(h)} | {h['need']:.3f} |"
                                                 if h else f"{t.get('reason', '-')} | - | - | - |"))
    lines += ["", "### Distance on each axis (holding candidate and nearest single point)", "",
              "| target | candidate | axis | value | target | point/target | target/point |", "|" + "---|" * 7]
    for t in doc["targets"]:
        cands = [("holding", t["holding"])] + ([("nearest point", t["nearest_point"])]
                                               if t["nearest_point"] is not t["holding"] else [])
        for name, c in cands:
            if c is None:
                continue
            for m, label, d in CURVE_AXES:
                r = c["ratios"][m]
                lines.append(f"| {t['id']} | {name}: {short(c)} | {label} | {num(r['value'], d)} | "
                             f"{num(r['target'], d)} | {num(r['point_over_target'], 3)} | "
                             f"{num(r['target_over_point'], 3)} |")
    lines += ["", "### Curve points (each a configuration at one concurrency; median [min, max] over admissible "
              "repetitions)", "",
              "| configuration | GPUs | C | TokenSpeed | amd-tracking | n admissible | total tok/s/GPU | "
              "output tok/s/GPU | P90 interactivity |", "|" + "---|" * 9]
    for p in doc["points"]:
        lines.append(f"| {p['config']} | {p['gpus']} | {p['conc']} | {p['tokenspeed_commit'] or '-'} | "
                     f"{p['amd_tracking_commit'] or '-'} | {p['n_admissible']} of {p['n_total']} | "
                     + " | ".join(stat_cell(p["values"][m], d) for m, _, d in CURVE_AXES) + " |")
    for g in doc["not_points"]:
        lines.append(f"| {g['config']} | {g['gpus']} | {g['conc']} | {g['tokenspeed_commit'] or '-'} | "
                     f"{g['amd_tracking_commit'] or '-'} | {g['n_admissible']} of {g['n_total']} | not a curve point: "
                     f"{g['reason']} | - | - |")
    lines += ["", "Segments (adjacent measured concurrencies of one configuration): "
              + ("; ".join(f"{s['config']} {s['gpus']} GPUs C={s['concs'][0]}-{s['concs'][1]}"
                           + (f" ({' / '.join(s['configs'])})" if s.get("configs") else "")
                           for s in doc["segments"]) or "none"), ""]
    for name, c in (doc.get("curve_configs") or {}).items():
        slots = "; ".join(f"{cfg} C={conc}: " + ", ".join(f"{k} {v}" for k, v in sl.items())
                          for cfg, by in c["slots"].items() for conc, sl in sorted(by.items(), key=lambda x: int(x[0])))
        lines += [f"Curve {name} (--curve-config): {', '.join(c['configs'])}; the same recipe, common script and "
                  f"server argv apart from {', '.join(c['allowed_to_differ'])} ({slots}).", ""]
    lines += ["### Repetitions the points rest on", "",
              "| point | measure | configuration | C | admissible | total tok/s/GPU | output tok/s/GPU | "
              "P90 interactivity | acceptance length | reasons |", "|" + "---|" * 10]
    for p in doc["points"]:
        for r in p["repetitions"]:
            lines.append(f"| {point_cell(r)} | {r['measure']} | {p['config']} | {p['conc']} | "
                         f"{'yes' if r['admissible'] else 'no'} | "
                         + " | ".join(num(r[m], d) for m, _, d in CURVE_AXES)
                         + f" | {num(r['acceptance_length'], 2)} | {'; '.join(r['reasons']) or '-'} |")
    lines += ["", "### Every candidate per target", "",
              "| target | candidate | values | ratio point/target | need | matches | beats |", "|" + "---|" * 7]
    for t in doc["targets"]:
        for c in t["candidates"]:
            lines.append(f"| {t['id']} | {short(c)} | {vals(c)} | {ratios(c)} | {c['need']:.3f} | "
                         f"{'yes' if c['matches'] else 'no'} | {'yes' if c['beats'] else 'no'} |")
    return "\n".join(lines) + "\n"


def parse_cell_options(out_of_scope: list[str], pending: list[str]) -> tuple[dict, dict]:
    """--out-of-scope ID=REASON and --pending GPUS:CONC=REASON."""
    scope, pend = {}, {}
    for spec in out_of_scope:
        rid, eq, reason = spec.partition("=")
        if not eq or not rid or not reason:
            raise SystemExit(f"--out-of-scope {spec!r}: expected ID=REASON")
        scope[rid] = reason
    for spec in pending:
        key, eq, reason = spec.partition("=")
        gpus, colon, conc = key.partition(":")
        if not eq or not colon or not gpus.isdigit() or not conc.isdigit() or not reason:
            raise SystemExit(f"--pending {spec!r}: expected GPUS:CONC=REASON")
        pend[(int(gpus), int(conc))] = reason
    return scope, pend


def position_markdown(groups: list[dict], reps: list[dict], reference: dict, admission: dict | None = None,
                      equivalences: list[dict] | None = None, cut: dict | None = None,
                      ratios: list[dict] | None = None) -> str:
    """positioning.md: the reference, the admission and pooling notes, each group beside its reference rows, every
    repetition, then the --profile-cut-s section (``cut``) and the --engine-point section (``ratios``)."""
    def ref_cell(value, ratio, digits):
        if not isinstance(value, (int, float)):
            return "-"
        return f"{value:.{digits}f}" + (f" ({ratio['ratio']:.3f})" if ratio else "")

    src = ", ".join(f"{u} sha256 {h}" for u, h in reference.get("source", {}).items())
    lines = [f"Reference: {src}, read {reference.get('read_at')}", ""]
    if admission is not None:
        lines += [f"Admissibility re-judged from the kept window files by {admission['tool']} at "
                  f"{admission_owner(admission)} {admission['commit']} (sha256 {admission['sha256']})"
                  + (f", KV checks re-derived against {admission['kv_table']['path']} (sha256 "
                     f"{admission['kv_table']['sha256']})" if admission.get("kv_table") else "") + ".", ""]
    for r in reps:  # --samples only
        if f := (r.get("admission_rejudged") or {}).get("samples_file"):
            lines += [f"Window samples sealed outside the point: {point_cell(r)} {r['measure']} {f['file']} "
                      f"sha256 {f['sha256']} (gpu_admission.py rejudge --samples).", ""]
    for eq in equivalences or []:
        if eq.get("added"):
            docs = [f for f in eq["files"] if f not in eq["added"]]
            lines += [f"Pooled {eq['kind']} commits {' and '.join(eq['commits'])} ({eq['repository']}): "
                      f"git diff --name-status only adds {', '.join(eq['added'])}"
                      + (f" and changes documentation: {', '.join(docs)}" if docs else "") + ".", ""]
            continue
        lines += [f"Pooled {eq['kind']} commits {' and '.join(eq['commits'])} ({eq['repository']}): "
                  f"git diff --name-only changes only documentation: {', '.join(eq['files']) or '(no file)'}.", ""]
    for g in groups:
        lines.append(f"### {group_heading(g)}: {g['n_admissible']} admissible of {g['n_total']} repetitions")
        lines.append("")
        refs = g["references"]
        head = ["metric", "TokenSpeed med [min, max]"] + [
            f"{r['engine']} {r['layout']} #{r['id']} (TS/ref)" for r in refs]
        lines += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for m, label, digits in POSITION_METRICS:
            cells = [label, stat_cell(g["summary"][m], digits)]
            cells += [ref_cell(r["values"][m], r["ratios"][m], digits) for r in refs]
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("| verdict (output tput/GPU vs P90 interactivity) | | "
                     + " | ".join(r["verdict_output"] for r in refs) + " |")
        lines.append("| verdict (total tput/GPU vs P90 interactivity) | | "
                     + " | ".join(r["verdict_total"] for r in refs) + " |")
        if not refs:
            lines.append("")
            lines.append("No reference row at this GPU count and concurrency.")
        lines.append("")
    errors_cell = lambda r: (  # noqa: E731 - '-' for a failed point, which has no aggregate
        "-" if r["request_errors"] is None and r["requests_profiled_total"] is None
        else f"{r['request_errors']}/{r['requests_profiled_total']}")
    gap_cell = lambda r: (  # noqa: E731 - --admission-from only: the re-judged window's gaps
        "; ".join(f"{g['end_utc']} {g['gap_s']} s" for g in r["admission_rejudged"]["gaps"])
        + (" (tolerated)" if r["admission_rejudged"]["gaps_tolerated"] else " (not tolerated)")
        if r.get("admission_rejudged", {}).get("gaps") else "-")
    extra = " sampler gaps (end, length) |" if admission is not None else ""
    lines += ["### Repetitions (each point's own values; only admissible ones enter the summary)", "",
              "| point | measure | config | GPUs | C | TokenSpeed commit | amd-tracking commit | "
              "output tput/GPU | total tput/GPU | P90 intvty | "
              "AL | configured s | duration s | errors/profiled | admissible | reasons |" + extra,
              "|" + "---|" * (16 + bool(extra))]
    for r in reps:
        lines.append(f"| {point_cell(r)} | {r['measure']} | {r['config']} | {r['gpus']} | {r['conc']} | "
                     f"{r['tokenspeed_commit'] or '-'} | {r['amd_tracking_commit'] or '-'} | "
                     f"{num(r['output_tput_per_gpu'], 2)} | {num(r['tput_per_gpu'], 1)} | "
                     f"{num(r['intvty_p90'], 1)} | {num(r['acceptance_length'], 2)} | "
                     f"{num(r['benchmark_duration_s'], 0)} | {num(r['duration_s'], 1)} | {errors_cell(r)} | "
                     f"{'yes' if r['admissible'] else 'no'} | {'; '.join(r['reasons']) or '-'} |"
                     + (f" {gap_cell(r)} |" if extra else ""))
    if cut is not None:  # --profile-cut-s only
        lines += ["", profile_cut_markdown(cut, reps).rstrip("\n")]
    if ratios is not None:  # --engine-point only
        lines += ["", repetition_ratios_markdown(ratios).rstrip("\n")]
    return "\n".join(lines) + "\n"


def sealed_samples(specs: list[str], points: list[Path]) -> dict[Path, dict[str, Path]]:
    """--samples POINT_DIR:MEASURE=FILE -> {resolved point dir: {measure: file}}; each POINT_DIR must be one of
    the --point directories and FILE must exist."""
    out: dict[Path, dict[str, Path]] = {}
    known = {p.resolve() for p in points}
    for spec in specs:
        directory, sep, rest = spec.partition(":")
        measure, eq, path = rest.partition("=")
        if not sep or not eq or not directory or not measure or not path:
            raise SystemExit(f"--samples {spec!r}: expected POINT_DIR:MEASURE=FILE")
        key = Path(directory).resolve()
        if key not in known:
            raise SystemExit(f"--samples {spec!r}: {directory} is not a --point directory")
        if not Path(path).is_file():
            raise SystemExit(f"--samples {spec!r}: no file {path}")
        out.setdefault(key, {})[measure] = Path(path)
    return out


def run_position(args) -> int:
    rc = load_range_compare(args.toolkit)
    reference = json.loads(args.position.read_text())
    admission = admission_tree(args.admission_from, args.admission_kv_table) if args.admission_from else None
    equivalences = [equivalence(kind, Path(repo), a, b, additions)  # --equivalent-{kind}[-additions], in this order
                    for additions in (False, True) for kind in ("tokenspeed", "amd-tracking")
                    for repo, a, b in getattr(args, f"equivalent_{kind.replace('-', '_')}"
                                                    + ("_additions" if additions else ""))]
    samples = sealed_samples(args.samples, args.point)
    reps = [r for directory in args.point
            for r in point_repetitions(directory, args.min_benchmark_duration_s, args.dataset, admission,
                                       samples.get(directory.resolve()), args.profile_cut_s or None,
                                       args.engine_point)]
    aliases = commit_aliases(equivalences)
    groups = position(reference, reps, rc, args.min_repetitions, aliases)
    cut = (profile_cut_groups(groups, reps, rc, args.profile_cut_s, aliases, args.profile_cut_over)
           if args.profile_cut_s else None)
    ratios = repetition_ratios(rc, reference, reps) if args.engine_point else None
    args.out.mkdir(parents=True, exist_ok=True)
    doc = {"reference": {"table": str(args.position), "read_at": reference.get("read_at"),
                         "source": reference.get("source")},
           "rule": {"min_repetitions": args.min_repetitions,
                    "min_benchmark_duration_s": args.min_benchmark_duration_s,
                    "benchmark_duration_source": str(BENCHMARK_COMMAND),
                    "dataset": args.dataset, "range_compare": str(args.toolkit / "numerics" / "range_compare.py")},
           "groups": groups, "repetitions": reps}
    if admission is not None:
        doc["rule"]["admission_from"] = admission
    if equivalences:
        doc["rule"]["equivalent_commits"] = equivalences
    if cut is not None:
        doc["profile_cut"] = cut
    if ratios is not None:  # --engine-point: the waiver's frameworks beside the rule it relaxes
        doc["rule"]["engine_point_frameworks"] = list(ENGINE_POINT_FRAMEWORKS)
        doc["repetition_ratios"] = ratios
    (args.out / "positioning.json").write_text(json.dumps(doc, indent=1) + "\n")
    md = position_markdown(groups, reps, reference, admission, equivalences, cut, ratios)
    (args.out / "positioning.md").write_text(md)
    if args.cells:
        scope, pend = parse_cell_options(args.out_of_scope, args.pending)
        table = cells(groups, reference, args.min_repetitions, scope, pend)
        (args.out / "cells.json").write_text(json.dumps(
            {"reference": doc["reference"], "rule": doc["rule"], "cells": table}, indent=1) + "\n")
        (args.out / "cells.md").write_text(cells_markdown(table, args.min_repetitions))
    if args.curve:
        judged = curve(rc, groups, reps, reference, args.min_repetitions, args.target, args.context, aliases,
                       parse_curve_configs(args.curve_config))
        # The positioning rule under its own key: curve()'s "rule" (CURVE_RULE) would replace a "rule" key.
        (args.out / "curve.json").write_text(json.dumps(
            {"reference": doc["reference"], "positioning_rule": doc["rule"], **judged}, indent=1) + "\n")
        curve_md = curve_markdown(judged)
        (args.out / "curve.md").write_text(curve_md)
        md += "\n" + curve_md
    if args.rank_rule:
        md += "\n" + run_rank(args, reference, rc, reps, admission, samples)
    print(md)
    return 0


# ---- rank mode: rule R over a target engine's and a reference engine's points (--rank-rule) -------------------

RANK_RULES = ("geomean-total-p90",)
RANK_RULE = (
    "rule R (geomean-total-p90; written 2026-12-22, before any ranking): at each concurrency C, r_T = the target "
    "engine's total tok/s/GPU / the reference engine's and r_I = the target's P90 interactivity / the reference's "
    "(the dashboard's: 1000 / ITL p90 in ms), each from the medians of admitted hours; s(C) = sqrt(r_T x r_I), the "
    "geometric mean of the dashboard's two axes. The worst point is the C with the smallest s, called only when it is "
    "below the next by more than the propagated spread; otherwise the tied points are named together. The same rule "
    "on the published rows (--rank-row) is reported beside it, and a verdict that differs between the two is said. "
    "Output tok/s/GPU, TTFT median and P90, pooled ms per output token and mean request time are reported beside the "
    "ranking, never ranked.")
RANK_SPREAD_RULE = (
    "each engine's one-hour relative SD per axis (total tok/s/GPU, P90 interactivity) is sigma = |h1 - h2| / sqrt(2) "
    "/ mean(h1, h2) over its repeated pair of admitted full hours (--rank-spread ROLE=A,B), carried to its other "
    "concurrencies; sigma_s(C) = 1/2 x sqrt(sigma_T,target^2 + sigma_T,reference^2 + sigma_I,target^2 + "
    "sigma_I,reference^2) (first order, independent, one-hour values, not divided by the number of hours). The "
    "smallest s is the worst point when (s_next - s_min) / s_min > 2 x sqrt(sigma_s(C_min)^2 + sigma_s(C_next)^2); "
    "otherwise every C with (s_C - s_min) / s_min <= 2 x sqrt(sigma_s(C_min)^2 + sigma_s(C)^2) is named with it as "
    "tied. On the published basis the reference's sigma is 0 (a published row has no spread here) and the target's "
    "is its own.")
RANK_PROVISIONAL_RULE = (
    "--rank-provisional: where an engine has no admissible repetition at a C (or a --rank-spread pair is not both "
    "admissible), its repetitions that are not admissible but have an aggregate stand in, and every value they touch "
    "(the engine's summary at C, r_T, r_I, s, sigma_s and the verdicts) is labelled provisional, with their reasons; "
    "without it such a C has no s and such a pair stops the run.")
RANK_ROLES = ("target", "reference")
# (key, label, digits) of the values printed beside the ranking (never ranked): POSITION_METRICS' and request_times.py's
RANK_BESIDE = [
    ("tput_per_gpu", "total tok/s/GPU", 1), ("output_tput_per_gpu", "output tok/s/GPU", 1),
    ("intvty_p90", "P90 interactivity", 2), ("itl_p90_ms", "ITL p90 ms", 3),
    ("ttft_median_s", "TTFT p50 s", 3), ("ttft_p90_s", "TTFT p90 s", 3),
    ("pooled_ms_per_output_token", "pooled ms/output token", 3), ("mean_request_time_s", "mean request time s", 2),
]
# request_times.py --json keys -> the repetition keys rank mode records them under
REQUEST_TIMES_KEYS = {"pooled_decode_ms_per_token": "pooled_ms_per_output_token",
                      "request_time_mean_s": "mean_request_time_s"}
REQUEST_TIMES_EXPORTS = (Path("aiperf") / "profile_export.jsonl",
                         Path("result") / "aiperf_artifacts" / "profile_export.jsonl")


def request_times(toolkit: Path, reps: list[dict]) -> dict[str, dict]:
    """Pooled ms per output token and mean request time of each repetition whose point has the client records
    (REQUEST_TIMES_EXPORTS), by the toolkit's serving/request_times.py (their owner; run as a subprocess with
    --json -, one input per point directory): {dir: {"pooled_ms_per_output_token", "mean_request_time_s",
    "requests"}}. A point without the records is absent."""
    dirs = sorted({r["dir"] for r in reps if any((Path(r["dir"]) / e).is_file() for e in REQUEST_TIMES_EXPORTS)})
    if not dirs:
        return {}
    tool = toolkit / "serving" / "request_times.py"
    run = subprocess.run([sys.executable, "-B", str(tool), "--json", "-",
                          *[f"p{i}={d}" for i, d in enumerate(dirs)]], capture_output=True, text=True, check=False)
    if run.returncode:
        raise SystemExit(f"request_times.py failed ({run.returncode}): {run.stderr.strip()[-2000:]}")
    by = {x["label"]: x for x in json.loads(run.stdout)["inputs"]}
    return {d: {**{ours: by[f"p{i}"].get(theirs) for theirs, ours in REQUEST_TIMES_KEYS.items()},
                "requests": by[f"p{i}"].get("requests")} for i, d in enumerate(dirs)}


def rank_summary(rc, reps: list[dict], provisional: bool) -> dict:
    """One engine at one C: the admissible repetitions, or with ``provisional`` (and none admissible) those with a
    total throughput that are not, labelled provisional; median and [min, max] of each RANK_BESIDE metric over
    them (range_compare.summarize). Refused when the repetitions used are of more than one configuration or
    commit (GROUP_KEY): rule R takes one build's hours at each C."""
    good = [r for r in reps if r["admissible"]]
    used, is_provisional = good, False
    if not good and provisional:
        used = [r for r in reps if isinstance(r.get("tput_per_gpu"), (int, float))]
        is_provisional = bool(used)
    builds = sorted({tuple(str(r.get(k)) for k in GROUP_KEY) for r in used})
    if len(builds) > 1:
        raise SystemExit("--rank-rule: one engine's repetitions at C=" + str(used[0].get("conc")) + " are of "
                         f"several builds ({'; '.join(', '.join(b) for b in builds)}); pass one build's points")
    metrics = [m for m, _, _ in RANK_BESIDE]
    srow = rc.summarize([{**r, "_k": 0} for r in used], ["_k"], metrics)[0] if used else {}
    return {"n_used": len(used), "n_admissible": len(good), "n_total": len(reps), "provisional": is_provisional,
            "build": dict(zip(GROUP_KEY, builds[0])) if builds else None,
            "used": [r["point"] for r in used],
            "reasons": sorted({x for r in used for x in r["reasons"]}) if is_provisional else [],
            "summary": {m: stat_dict(rc.stat(srow, m)) if srow else None for m in metrics}}


def sigma_pair(role: str, a: dict, b: dict, provisional: bool) -> dict:
    """RANK_SPREAD_RULE's one-hour relative SD of one engine per axis from its repeated pair (two repetitions)."""
    bad = [r for r in (a, b) if not r["admissible"]]
    if bad and not provisional:
        raise SystemExit(f"--rank-spread {role}: {', '.join(r['point'] for r in bad)} not admissible "
                         f"({'; '.join(x for r in bad for x in r['reasons'])}); --rank-provisional uses it labelled")
    out = {"role": role, "points": [point_label(Path(r["dir"])) for r in (a, b)], "conc": [a["conc"], b["conc"]],
           "provisional": bool(bad), "reasons": sorted({x for r in bad for x in r["reasons"]}), "axes": {}}
    for axis, key in (("total", "tput_per_gpu"), ("p90_interactivity", "intvty_p90")):
        h1, h2 = a.get(key), b.get(key)
        if not isinstance(h1, (int, float)) or not isinstance(h2, (int, float)):
            raise SystemExit(f"--rank-spread {role}: no {key} in {a['point']} or {b['point']}")
        mean = (h1 + h2) / 2
        out["axes"][axis] = {"h1": h1, "h2": h2, "mean": mean, "abs_diff": abs(h1 - h2),
                             "sigma": abs(h1 - h2) / 2 ** 0.5 / mean}
    return out


def sigma_s(sigmas: list[float]) -> float:
    """RANK_SPREAD_RULE: the relative SD of s(C), 1/2 x sqrt of the sum of the squared per-axis sigmas."""
    return 0.5 * sum(x * x for x in sigmas) ** 0.5


def rank_verdict(entries: list[dict]) -> dict:
    """RANK_SPREAD_RULE's verdict over entries {"conc", "s", "sigma_s", "provisional"}: the worst point, or the
    points tied with the smallest s, with the arithmetic for every other C (gap = (s_C - s_min) / s_min, bound =
    2 sqrt(sigma_s(C_min)^2 + sigma_s(C)^2))."""
    have = sorted((e for e in entries if e.get("s") is not None), key=lambda e: (e["s"], e["conc"]))
    if len(have) < 2:
        return {"verdict": "no ranking", "why": f"{len(have)} concurrency with an s", "worst": None, "tied": [],
                "named": [e["conc"] for e in have], "checks": [],
                "provisional": any(e["provisional"] for e in have)}
    low = have[0]
    checks = []
    for e in have[1:]:
        gap = (e["s"] - low["s"]) / low["s"]
        bound = 2 * (low["sigma_s"] ** 2 + e["sigma_s"] ** 2) ** 0.5
        checks.append({"conc": e["conc"], "s": e["s"], "gap": gap, "bound": bound, "within": gap <= bound})
    called = not checks[0]["within"]
    tied = [c["conc"] for c in checks if c["within"]]
    return {"verdict": "worst" if called else "tied", "worst": low["conc"] if called else None, "tied": tied,
            "named": [low["conc"], *tied], "s_min": low["s"], "conc_min": low["conc"], "checks": checks,
            "provisional": any(e["provisional"] for e in have)}


def verdict_text(v: dict) -> str:
    """A rank_verdict as one sentence."""
    tag = " (provisional)" if v["provisional"] else ""
    if v["verdict"] == "no ranking":
        return f"no ranking: {v['why']}{tag}"
    nxt = v["checks"][0]
    if v["verdict"] == "worst":
        return (f"worst point C={v['worst']}{tag}: s={v['s_min']:.4f}, below the next (C={nxt['conc']}, "
                f"s={nxt['s']:.4f}) by {nxt['gap']:.2%} > bound {nxt['bound']:.2%}")
    return (f"tied{tag}: C={', C='.join(str(c) for c in v['named'])} (smallest s={v['s_min']:.4f} at "
            f"C={v['conc_min']}; " + "; ".join(f"C={c['conc']} {c['gap']:.2%} {'<=' if c['within'] else '>'} "
                                                f"{c['bound']:.2%}" for c in v["checks"]) + ")")


def parse_rank_spreads(specs: list[str]) -> dict[str, tuple[Path, Path]]:
    """--rank-spread ROLE=A,B (ROLE in RANK_ROLES, once each) -> {role: (A, B)}."""
    out: dict[str, tuple[Path, Path]] = {}
    for spec in specs:
        role, eq, pair = spec.partition("=")
        dirs = [x for x in pair.split(",") if x]
        if not eq or role not in RANK_ROLES or len(dirs) != 2:
            raise SystemExit(f"--rank-spread {spec!r}: expected ROLE=A,B with ROLE one of {', '.join(RANK_ROLES)}")
        if role in out:
            raise SystemExit(f"--rank-spread {role}: given twice")
        out[role] = (Path(dirs[0]), Path(dirs[1]))
    missing = [r for r in RANK_ROLES if r not in out]
    if missing:
        raise SystemExit(f"--rank-rule needs --rank-spread for {', '.join(missing)} (each engine's repeated pair)")
    return out


def rank_rows(reference: dict, ids: list[str]) -> list[dict]:
    """--rank-row IDs: the published rows of the table, one per concurrency, each with the table's other rows of its
    engine, GPU count and concurrency ("others", each marked "newer" when its (date, run_started_at) is later than the
    row's)."""
    by = {str(r["id"]): r for r in reference["rows"]}
    unknown = [i for i in ids if i not in by]
    if unknown:
        raise SystemExit(f"--rank-row {', '.join(unknown)}: no reference row with that id")
    rows = [by[i] for i in ids]
    concs = [r.get("conc") for r in rows]
    if len(set(concs)) != len(concs):
        raise SystemExit("--rank-row: two rows at one concurrency")
    out = []
    for r in rows:
        when = lambda x: (str(x.get("date") or ""), str(x.get("run_started_at") or ""))  # noqa: E731
        others = [{"id": o["id"], "engine": o.get("engine"), "layout": o.get("layout"), "date": o.get("date"),
                   "run_started_at": o.get("run_started_at"), "tput_per_gpu": o.get("tput_per_gpu"),
                   "intvty_p90": o.get("intvty_p90"), "newer": when(o) > when(r)}
                  for o in reference["rows"] if o is not r and o.get("engine") == r.get("engine")
                  and o.get("gpus") == r.get("gpus") and o.get("conc") == r.get("conc")]
        out.append({**{k: r.get(k) for k in ("id", "engine", "layout", "gpus", "conc", "date", "image", "tput_per_gpu",
                                               "output_tput_per_gpu", "intvty_p90", "itl_p90_ms", "ttft_median_s",
                                               "ttft_p90_s", "producer_commit", "bound_commit")}, "others": others})
    return out


def rank(rc, reference: dict, target: list[dict], ref_reps: list[dict], spreads: dict[str, tuple[dict, dict]],
         rows: list[dict], provisional: bool) -> dict:
    """Rule R (RANK_RULE, RANK_SPREAD_RULE) on the local basis (target / reference medians at each C both have) and
    on the published basis (target / --rank-row at its C)."""
    sig = {role: sigma_pair(role, *spreads[role], provisional) for role in RANK_ROLES}
    roles = {"target": target, "reference": ref_reps}
    concs = sorted({r["conc"] for reps in roles.values() for r in reps if isinstance(r.get("conc"), int)}
                   | {r["conc"] for r in rows})
    per_c = {}
    for c in concs:
        per_c[c] = {role: rank_summary(rc, [r for r in reps if r["conc"] == c], provisional) if any(
            r["conc"] == c for r in reps) else None for role, reps in roles.items()}
    med = lambda s, m: (s["summary"][m] or {}).get("median") if s else None  # noqa: E731
    local_sigmas = [sig[role]["axes"][axis]["sigma"] for role in RANK_ROLES for axis in ("total", "p90_interactivity")]
    local_sig_s = sigma_s(local_sigmas)
    published_sig_s = sigma_s([sig["target"]["axes"][a]["sigma"] for a in ("total", "p90_interactivity")])

    def entry(c, t, r, tt, ti, rt_, ri, prov, s_sig, extra):
        if None in (tt, ti, rt_, ri):
            missing = ("no target point" if t is None else "no reference point" if r is None
                       else "no admissible target hour" if not t["n_used"]
                       else "no admissible reference hour" if not r["n_used"] else "no value")
            return {"conc": c, **extra, "s": None, "sigma_s": s_sig, "provisional": prov, "missing": missing}
        r_t, r_i = tt / rt_, ti / ri
        return {"conc": c, **extra, "target_total": tt, "reference_total": rt_, "r_T": r_t,
                "target_p90": ti, "reference_p90": ri, "r_I": r_i, "s": (r_t * r_i) ** 0.5,
                "sigma_s": s_sig, "provisional": prov}

    local = []
    for c in concs:
        t, r = per_c[c]["target"], per_c[c]["reference"]
        prov = bool((t and t["provisional"]) or (r and r["provisional"]) or sig["target"]["provisional"]
                    or sig["reference"]["provisional"])
        local.append(entry(c, t, r, med(t, "tput_per_gpu"), med(t, "intvty_p90"), med(r, "tput_per_gpu"),
                           med(r, "intvty_p90"), prov, local_sig_s, {}))
    published = []
    for row in rows:
        c = row["conc"]
        t = per_c[c]["target"]
        prov = bool((t and t["provisional"]) or sig["target"]["provisional"])
        published.append(entry(c, t, row, med(t, "tput_per_gpu"), med(t, "intvty_p90"), row.get("tput_per_gpu"),
                               row.get("intvty_p90"), prov, published_sig_s, {"row": row["id"]}))
    v_local, v_pub = rank_verdict(local), rank_verdict(published)
    same = (v_local["verdict"], v_local["named"]) == (v_pub["verdict"], v_pub["named"])
    return {"rule": RANK_RULE, "spread_rule": RANK_SPREAD_RULE,
            "provisional_rule": RANK_PROVISIONAL_RULE if provisional else None, "rank_rule": RANK_RULES[0],
            "reference": {"read_at": reference.get("read_at"), "source": reference.get("source")},
            "sigma": sig, "sigma_s_local": local_sig_s, "sigma_s_published": published_sig_s,
            "per_concurrency": {str(c): v for c, v in per_c.items()}, "rows": rows,
            "local": {"entries": local, "verdict": v_local}, "published": {"entries": published, "verdict": v_pub},
            "verdicts_agree": same if rows else None,
            "repetitions": {role: reps for role, reps in roles.items()}}


def rank_markdown(doc: dict) -> str:
    """rank.md: the rule and spread formula, each engine's sigma with its inputs, both bases with their verdicts, the
    values beside the ranking and every repetition read."""
    p = lambda x: " (provisional)" if x else ""  # noqa: E731
    lines = ["## Rule R (--rank-rule geomean-total-p90)", "", doc["rule"], "", "Spread: " + doc["spread_rule"], ""]
    if doc["provisional_rule"]:
        lines += [doc["provisional_rule"], ""]
    src = ", ".join(f"{u} sha256 {h}" for u, h in (doc["reference"].get("source") or {}).items())
    lines += [f"Published rows: {src or '-'}, read {doc['reference'].get('read_at')}", "",
              "### Each engine's one-hour relative SD per axis", "",
              "| engine | pair | axis | h1 | h2 | mean | abs(h1 - h2) | sigma | provisional |", "|" + "---|" * 9]
    for role in RANK_ROLES:
        s = doc["sigma"][role]
        pair = " / ".join(point_cell(x) for x in s["points"])
        for axis, a in s["axes"].items():
            lines.append(f"| {role} | {pair} (C={s['conc'][0]}, {s['conc'][1]}) | {axis} | {a['h1']:.4f} | "
                         f"{a['h2']:.4f} | {a['mean']:.4f} | {a['abs_diff']:.4f} | {a['sigma']:.6f} | "
                         f"{'yes: ' + '; '.join(s['reasons']) if s['provisional'] else 'no'} |")
    sg = {(role, axis): doc["sigma"][role]["axes"][axis]["sigma"] for role in RANK_ROLES
          for axis in ("total", "p90_interactivity")}
    lines += ["", "sigma_s local = 1/2 x sqrt(" + " + ".join(f"{sg[k]:.6f}^2" for k in sg) + f") = "
              f"{doc['sigma_s_local']:.6f}"
              + p(doc["sigma"]["target"]["provisional"] or doc["sigma"]["reference"]["provisional"]),
              "sigma_s published = 1/2 x sqrt(" + " + ".join(f"{sg[('target', a)]:.6f}^2" for a in
                                                         ("total", "p90_interactivity"))
              + f" + 0^2 + 0^2) = {doc['sigma_s_published']:.6f}" + p(doc["sigma"]["target"]["provisional"]), ""]
    for basis, title in (("local", "Local basis: target / reference medians of hours"),
                         ("published", "Published basis: target medians / the published rows")):
        part = doc[basis]
        if basis == "published" and not part["entries"]:
            lines += [f"### {title}", "", "No --rank-row given.", ""]
            continue
        ref_head = "row" if basis == "published" else "reference"
        lines += [f"### {title}", "", ("| C | row " if basis == "published" else "| C ")
                  + f"| target total | {ref_head} total | r_T | target P90 | {ref_head} P90 | r_I | s(C) | sigma_s(C) "
                  "| provisional |", "|" + "---|" * (11 if basis == "published" else 10)]
        for e in part["entries"]:
            head = f"| {e['conc']} " + (f"| {e['row']} " if basis == "published" else "")
            if e["s"] is None:
                lines.append(head + f"| {e.get('missing')} |" + " - |" * 8
                             + f" {'yes' if e['provisional'] else 'no'} |")
                continue
            lines.append(head + f"| {e['target_total']:.2f} | {e['reference_total']:.2f} | {e['r_T']:.4f} | "
                         f"{e['target_p90']:.2f} | {e['reference_p90']:.2f} | {e['r_I']:.4f} | {e['s']:.4f} | "
                         f"{e['sigma_s']:.4%} | {'yes' if e['provisional'] else 'no'} |")
        v = part["verdict"]
        lines += ["", "Verdict: " + verdict_text(v), ""]
        if v["checks"]:
            lines += ["| C | s(C) | (s(C) - s_min) / s_min | 2 x sqrt(sigma_s(C_min)^2 + sigma_s(C)^2) | within |",
                      "|" + "---|" * 5]
            lines += [f"| {c['conc']} | {c['s']:.4f} | {c['gap']:.4%} | {c['bound']:.4%} | "
                      f"{'yes' if c['within'] else 'no'} |" for c in v["checks"]]
            lines.append("")
    if doc["verdicts_agree"] is not None:
        lines += ["Local and published verdicts " + ("agree." if doc["verdicts_agree"] else
                                                     "DIFFER: " + verdict_text(doc["local"]["verdict"]) + " (local) vs "
                                                     + verdict_text(doc["published"]["verdict"]) + " (published)."), ""]
    if doc["rows"]:
        lines += ["### The published rows and the table's other rows of the same engine, GPUs and C", "",
                  "| C | row | engine | layout | GPUs | date | total tok/s/GPU | output tok/s/GPU | "
                  "P90 interactivity | ITL p90 ms | TTFT p50 s | TTFT p90 s | other rows (newer?) |", "|" + "---|" * 13]
        for r in doc["rows"]:
            others = "; ".join(f"#{o['id']} {o['layout']} {o['date']} ({'newer' if o['newer'] else 'older'})"
                               for o in r["others"]) or "none"
            lines.append(f"| {r['conc']} | {r['id']} | {r['engine']} | {r['layout']} | {r['gpus']} | {r['date']} | "
                         f"{num(r['tput_per_gpu'], 2)} | {num(r['output_tput_per_gpu'], 2)} | "
                         f"{num(r['intvty_p90'], 2)} | {num(r['itl_p90_ms'], 3)} | {num(r['ttft_median_s'], 3)} | "
                         f"{num(r['ttft_p90_s'], 3)} | {others} |")
        lines.append("")
    lines += ["### Beside the ranking (never ranked): median [min, max] over the hours used", "",
              "| C | engine | hours used (admissible of total) | " + " | ".join(label for _, label, _ in RANK_BESIDE)
              + " | provisional |", "|" + "---|" * (4 + len(RANK_BESIDE))]
    for c, both in doc["per_concurrency"].items():
        for role in RANK_ROLES:
            s = both[role]
            if s is None:
                lines.append(f"| {c} | {role} | no point |" + " - |" * len(RANK_BESIDE) + " - |")
                continue
            lines.append(f"| {c} | {role} | {s['n_used']} ({s['n_admissible']} of {s['n_total']}) | "
                         + " | ".join(stat_cell(s["summary"][m], d) for m, _, d in RANK_BESIDE)
                         + f" | {'yes: ' + '; '.join(s['reasons']) if s['provisional'] else 'no'} |")
    lines += ["", "### Repetitions read", "",
              "| engine | point | framework | C | admissible | " + " | ".join(label for _, label, _ in RANK_BESIDE)
              + " | reasons |", "|" + "---|" * (6 + len(RANK_BESIDE))]
    for role in RANK_ROLES:
        for r in doc["repetitions"][role]:
            lines.append(f"| {role} | {point_cell(r)} | {r.get('framework') or '-'} | {r['conc']} | "
                         f"{'yes' if r['admissible'] else 'no'} | "
                         + " | ".join(num(r.get(m), d) for m, _, d in RANK_BESIDE)
                         + f" | {'; '.join(r['reasons']) or '-'} |")
    return "\n".join(lines) + "\n"


def run_rank(args, reference: dict, rc, target: list[dict], admission: dict | None, samples: dict) -> str:
    """--rank-rule: read the reference engine's points (--engine-point's waiver) and the spread pairs, add
    request_times.py's values to every repetition, rank (RANK_RULE) and write <out>/rank.json and rank.md."""
    read: dict[tuple[str, bool], list[dict]] = {}

    def reps_of(directory: Path, engine_point: bool) -> list[dict]:
        key = (str(directory.resolve()), engine_point)
        if key not in read:
            read[key] = point_repetitions(directory, args.min_benchmark_duration_s, args.dataset, admission,
                                          samples.get(directory.resolve()), None, engine_point)
        return read[key]

    for d in args.point:
        read.setdefault((str(d.resolve()), args.engine_point), [r for r in target if r["dir"] == str(d)])
    ref_reps = [r for d in args.rank_reference_point for r in reps_of(d, True)]
    pairs = {}
    for role, (a, b) in parse_rank_spreads(args.rank_spread).items():
        got = [reps_of(d, role == "reference" or args.engine_point) for d in (a, b)]
        if any(len(x) != 1 for x in got):
            raise SystemExit(f"--rank-spread {role}: each point must hold one repetition")
        pairs[role] = (got[0][0], got[1][0])
    times = request_times(args.toolkit, [r for reps in read.values() for r in reps])
    for reps in read.values():
        for r in reps:
            r.update({k: (times.get(r["dir"]) or {}).get(k) for k in REQUEST_TIMES_KEYS.values()})
            r["request_times_requests"] = (times.get(r["dir"]) or {}).get("requests")
    rows = rank_rows(reference, args.rank_row)
    doc = rank(rc, reference, target, ref_reps, pairs, rows, args.rank_provisional)
    doc["request_times"] = str(args.toolkit / "serving" / "request_times.py")
    (args.out / "rank.json").write_text(json.dumps(doc, indent=1) + "\n")
    md = rank_markdown(doc)
    (args.out / "rank.md").write_text(md)
    return md


# ---- budget mode: what a published row asks of one GPU ---------------------------------------------------------

BUDGET_RULE = (
    "Per GPU of the row (its gpus): sessions = conc / gpus; input = tput_per_gpu - output_tput_per_gpu; computed "
    "prefill = input x (1 - server_gpu_cache_hit_rate), the uncached tokens the engine prefilled; decoding = "
    "output_tput_per_gpu x itl_median_ms / 1000, the requests decoding at once (Little's law with the median ITL "
    "standing for the mean time per output token); round_ms = ITL x acceptance at the median and at P90 (one "
    "speculative round per accepted burst), rounds_per_s = 1000 / median round_ms. For each --prefill-rate NAME=R "
    "(prefill tokens per second one GPU of a layout sustains): prefill_share = computed / R, the part of each second "
    "prefill rounds take, and decode_round_budget_ms = (1 - prefill_share) x median round_ms, the decode round that "
    "would still give the row's median ITL if prefill and decode rounds take turns on the GPU (mixed rounds overlap "
    "them, so this is a bound, not a prediction); prefill_share >= 1 leaves none (infeasible). Every DP rank is "
    "assumed to carry an equal share. A KV-offload row's GPU-cache misses include tokens loaded from host memory, "
    "so its computed prefill is an upper bound.")


def budget_row(row: dict, acceptance: float, rates: dict[str, float]) -> dict:
    """One reference row's per-GPU budget (BUDGET_RULE)."""
    need = ("gpus", "conc", "tput_per_gpu", "output_tput_per_gpu", "itl_median_ms", "itl_p90_ms",
            "server_gpu_cache_hit_rate")
    missing = [k for k in need if not isinstance(row.get(k), (int, float)) or row.get(k) is None]
    head = {k: row.get(k) for k in ("id", "engine", "layout", "gpus", "conc", "tput_per_gpu", "output_tput_per_gpu",
                                    "intvty_p90", "itl_median_ms", "itl_p90_ms", "server_gpu_cache_hit_rate")}
    head["id"] = str(head["id"])
    if missing:
        return {**head, "missing": missing}
    gpus, out = row["gpus"], row["output_tput_per_gpu"]
    inp = row["tput_per_gpu"] - out
    computed = inp * (1 - row["server_gpu_cache_hit_rate"])
    round_median, round_p90 = row["itl_median_ms"] * acceptance, row["itl_p90_ms"] * acceptance
    layouts = {}
    for name, rate in rates.items():
        share = computed / rate
        layouts[name] = {"prefill_tok_s_per_gpu": rate, "prefill_share": share,
                         "decode_round_budget_ms": max(0.0, 1 - share) * round_median, "feasible": share < 1}
    return {**head, "acceptance": acceptance, "sessions_per_gpu": row["conc"] / gpus, "input_per_gpu": inp,
            "computed_prefill_per_gpu": computed, "decoding_per_gpu": out * row["itl_median_ms"] / 1000,
            "round_ms_median": round_median, "round_ms_p90": round_p90, "rounds_per_s": 1000 / round_median,
            "layouts": layouts}


def parse_rates(specs: list[str]) -> dict[str, float]:
    """--prefill-rate NAME=TOK_S -> {NAME: TOK_S}; refused unless TOK_S > 0 and NAME is new."""
    rates: dict[str, float] = {}
    for spec in specs:
        name, eq, value = spec.partition("=")
        try:
            rate = float(value)
        except ValueError:
            rate = 0.0
        if not eq or not name or rate <= 0 or name in rates:
            raise SystemExit(f"--prefill-rate {spec!r}: expected NAME=TOK_S with a new NAME and TOK_S > 0")
        rates[name] = rate
    return rates


def budget_markdown(doc: dict) -> str:
    lines = [f"Budget per GPU of each row (table read {doc['reference']['read_at']}; acceptance "
             f"{doc['acceptance']:g}). {BUDGET_RULE}", "",
             "| id | engine | layout | GPUs | C | sessions/GPU | input tok/s/GPU | computed prefill tok/s/GPU | "
             "output tok/s/GPU | decoding/GPU | round ms (median ITL) | round ms (P90 ITL) | rounds/s |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in doc["rows"]:
        if r.get("missing"):
            lines.append(f"| {r['id']} | {r['engine']} | {r['layout']} | {r['gpus']} | {r['conc']} | "
                         f"missing {', '.join(r['missing'])} |" + " |" * 8)
            continue
        lines.append(f"| {r['id']} | {r['engine']} | {r['layout']} | {r['gpus']} | {r['conc']} | "
                     f"{r['sessions_per_gpu']:.1f} | {r['input_per_gpu']:.0f} | {r['computed_prefill_per_gpu']:.0f} | "
                     f"{r['output_tput_per_gpu']:.1f} | {r['decoding_per_gpu']:.1f} | {r['round_ms_median']:.2f} | "
                     f"{r['round_ms_p90']:.2f} | {r['rounds_per_s']:.1f} |")
    if doc["rates"]:
        lines += ["", "| id | layout prefill rate | tok/s/GPU | prefill share | decode round budget ms | feasible |",
                  "|---|---|---|---|---|---|"]
        for r in doc["rows"]:
            for name, v in (r.get("layouts") or {}).items():
                lines.append(f"| {r['id']} | {name} | {v['prefill_tok_s_per_gpu']:.0f} | {v['prefill_share']:.3f} | "
                             f"{v['decode_round_budget_ms']:.2f} | {'yes' if v['feasible'] else 'no'} |")
    return "\n".join(lines) + "\n"


def run_budget(args) -> int:
    reference = json.loads(args.budget.read_text())
    rows = reference["rows"]
    ids = [str(r["id"]) for r in rows]
    unknown = [t for t in args.target if t not in ids]
    if unknown:
        raise SystemExit(f"--target {', '.join(unknown)}: no reference row with that id in {args.budget}")
    chosen = [r for r in rows if not args.target or str(r["id"]) in args.target]
    rates = parse_rates(args.prefill_rate)
    doc = {"reference": {"table": str(args.budget), "table_sha256": hashlib.sha256(args.budget.read_bytes()).hexdigest(),
                         "read_at": reference.get("read_at")},
           "rule": BUDGET_RULE, "acceptance": args.acceptance, "rates": rates,
           "rows": [budget_row(r, args.acceptance, rates) for r in chosen]}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "budget.json").write_text(json.dumps(doc, indent=1) + "\n")
    text = budget_markdown(doc)
    (args.out / "budget.md").write_text(text)
    print(text, end="")
    return 0


def main(argv: list[str] | None = None) -> int:
    summary, _, details = __doc__.partition("\n\n")
    parser = argparse.ArgumentParser(description=summary, epilog=details,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inferencex", type=Path, required=True,
                        help="InferenceX checkout's inferencex-e2e directory (read only)")
    parser.add_argument("--model", help="dashboard model, e.g. DeepSeek-V4.1-Flash (table mode)")
    parser.add_argument("--model-key", help="matrix model-prefix, e.g. dsv41flash (table mode)")
    parser.add_argument("--hardware", help="dashboard hardware, e.g. mi355x (table mode)")
    parser.add_argument("--precision", help="matrix precision, e.g. fp4 (table mode)")
    parser.add_argument("--out", type=Path, required=True, help="output directory")
    parser.add_argument("--replay", type=Path,
                        help="a responses/ directory a previous run saved: rebuild from it, no API read")
    parser.add_argument("--as-of", metavar="YYYY-MM-DD",
                        help="table mode: the rows the dashboard showed as of this day (benchmarks read with "
                             "date=DATE, exact=false), not its latest")
    parser.add_argument("--bind-at-producer", type=Path, metavar="INFERENCEX_CLONE",
                        help="table mode: bind each row at its own producing commit (producer_commit), not at the "
                             "--inferencex checkout: `git archive` of that commit of this InferenceX Git clone, with "
                             "the utils/srt-slurm commit it pins, in a temporary directory; records bound_commit and "
                             "srt_slurm_commit per row (a missing commit is fetched with published_curve.fetch_commit)")
    parser.add_argument("--srt-slurm", type=Path, metavar="SRT_SLURM_CLONE",
                        help="with --bind-at-producer: the srt-slurm Git clone holding each pinned commit (default: "
                             "the clone's initialized submodule)")
    pos = parser.add_argument_group("positioning mode (--position)")
    pos.add_argument("--position", type=Path, metavar="TABLE_JSON",
                     help="a saved table.json of this tool: position --point directories against its rows")
    pos.add_argument("--point", type=Path, action="append", default=[],
                     help="a TokenSpeed point directory (InferenceX aggregate agentic-cN.json, its "
                          ".acceptance.json, run.json, measure/<name>/), or one keep_point.sh --failed "
                          "marked (failed.json: listed as not admissible, with the reason); repeatable, "
                          "one per repetition")
    pos.add_argument("--engine-point", action="store_true",
                     help="the --point directories may hold a reference engine's run (InferenceX aggregate framework "
                          "atom, sglang or vllm, served by the toolkit's serving/manage_server.py; its run.json has no "
                          "tokenspeed_source_check, which then is no reason), and every repetition, admissible or not, "
                          "is listed beside the published rows at its GPU count and concurrency with run / row ratios "
                          "(repetition_ratios); the summary and verdicts are unchanged")
    pos.add_argument("--toolkit", type=Path, help="toolkit checkout holding numerics/range_compare.py")
    pos.add_argument("--min-repetitions", type=int,
                     help="admissible repetitions a verdict needs (required with --position; fewer: 'positioned (n=K)')")
    pos.add_argument("--min-benchmark-duration-s", "--min-duration-s", dest="min_benchmark_duration_s",
                     type=float,
                     help="a repetition's configured agentx profile --benchmark-duration (the point's "
                          "aiperf/benchmark_command.txt, InferenceX's record of the argv it ran) must "
                          "reach this (required with --position: the scenario's); the measured duration_seconds is "
                          "listed, not gated. --min-duration-s is an alias")
    pos.add_argument("--dataset",
                     help="the trace dataset a repetition must have replayed (required with --position)")
    pos.add_argument("--admission-from", type=Path, metavar="AMD_TRACKING_OR_TOOLKIT_TREE",
                     help="re-derive each repetition's measurement-window and point verdicts from the kept files "
                          "with this tree's gpu_admission.py rejudge (committed, clean): an amd-tracking tree's "
                          "apps/shared/gpu_admission.py or a toolkit tree's serving/gpu_admission.py port (the one "
                          "manage_server.py judges with), in place of the recorded verdicts; records which tool, "
                          "its path and the tree's HEAD commit and lists the tolerated gaps")
    for kind in ("tokenspeed", "amd-tracking"):
        pos.add_argument(f"--equivalent-{kind}", nargs=3, action="append", default=[],
                         metavar=("REPO", "COMMIT_A", "COMMIT_B"),
                         help=f"pool the {kind} commits A and B (full hashes) into one group when "
                              "`git diff --name-only A B` in REPO lists only *.md files; refused otherwise "
                              "(repeatable)")
        pos.add_argument(f"--equivalent-{kind}-additions", nargs=3, action="append", default=[],
                         metavar=("REPO", "COMMIT_A", "COMMIT_B"),
                         help=f"as --equivalent-{kind}, and B may also add files (a new configuration, a test): "
                              "no file of A but *.md is modified, deleted or renamed (repeatable)")
    pos.add_argument("--admission-kv-table", type=Path, metavar="KV_TABLE",
                     help="with --admission-from: pass --kv-table KV_TABLE to every gpu_admission.py rejudge (the "
                          "tree's rejudge must take it): each point's KV check re-derived against this kv-capacity "
                          "table instead of its stored kv-capacity-check.json; recorded with its SHA-256")
    pos.add_argument("--samples", action="append", default=[], metavar="POINT_DIR:MEASURE=FILE",
                     help="with --admission-from: the measurement window's samples.jsonl sealed outside that --point, "
                          "passed to gpu_admission.py rejudge --samples MEASURE=FILE (used only when its SHA-256 is "
                          "the stored verdict's); listed with its SHA-256 in positioning.md (repeatable)")
    pos.add_argument("--profile-cut-s", type=float, nargs="+", action="extend", default=[], metavar="S",
                     help="screen cut (never admissible, never a verdict): InferenceX's metrics over the requests an "
                          "AgentX profile of S seconds would keep (aiperf/profile_export.jsonl), per group and as a "
                          "same-cut ratio between groups (repeatable)")
    pos.add_argument("--profile-cut-over", metavar="COMMIT_LABEL",
                     help="the --profile-cut-s ratio baseline: the group whose TokenSpeed (or amd-tracking) commit "
                          "label, as the group headings print it, is this (default: the first group)")
    pos.add_argument("--cells", action="store_true",
                     help="also write <out>/cells.json and cells.md: one cell per reference row, the row beside "
                          "TokenSpeed's best configuration point at its GPU count and concurrency (ahead on the "
                          "match rule, else the highest median output per GPU, among points with "
                          "--min-repetitions admissible repetitions) and every other configuration measured there")
    pos.add_argument("--out-of-scope", action="append", default=[], metavar="ID=REASON",
                     help="with --cells: a reference row listed as out of scope, with the reason (repeatable)")
    pos.add_argument("--pending", action="append", default=[], metavar="GPUS:CONC=REASON",
                     help="with --cells: an incomplete cell marked 'pending this round', with the reason (repeatable)")
    pos.add_argument("--curve", action="store_true",
                     help="also write <out>/curve.json and curve.md: each target judged on the curve of every "
                          "configuration's points (any layout and GPU count; the line between adjacent measured "
                          "concurrencies of one configuration), with its verdict (beats / matches / behind), the "
                          "holding point or segment, the distance on each axis and the repetitions it rests on")
    pos.add_argument("--target", action="append", default=[], metavar="ID",
                     help="--curve's: a reference row id to judge as a target (repeatable; default every row); "
                          "with --position it turns --curve on")
    pos.add_argument("--context", action="append", default=[], metavar="ID",
                     help="--curve's: a reference row id judged beside the targets for context only (repeatable); "
                          "with --position it turns --curve on")
    pos.add_argument("--curve-config", action="append", default=[], metavar="NAME=CONFIG,CONFIG[,...]",
                     help="with --curve: draw these serving configurations as one curve NAME (their points join "
                          "into segments), refused unless every repetition's emitted server argv is the same apart "
                          "from the per-concurrency slot settings and ports (repeatable)")
    rk = parser.add_argument_group("rank mode (--rank-rule, with --position)")
    rk.add_argument("--rank-rule", choices=RANK_RULES,
                    help="with --position: rank the concurrencies by rule R (RANK_RULE): the --point directories are "
                         "the target engine's hours, --rank-reference-point the reference engine's, --rank-spread each "
                         "engine's repeated pair, --rank-row the published rows; writes <out>/rank.json and rank.md")
    rk.add_argument("--rank-reference-point", type=Path, action="append", default=[], metavar="DIR",
                    help="with --rank-rule: a kept point of the reference engine (read as --engine-point reads one); "
                         "repeatable, one per hour")
    rk.add_argument("--rank-spread", action="append", default=[], metavar="ROLE=A,B",
                    help="with --rank-rule (required, once for target and once for reference): the engine's repeated "
                         "pair of full hours whose one-hour relative SD per axis is carried to its other "
                         "concurrencies (RANK_SPREAD_RULE)")
    rk.add_argument("--rank-row", action="append", default=[], metavar="ID",
                    help="with --rank-rule: the published reference row at its concurrency (one per C, repeatable): "
                         "the published basis, with the table's other rows of its engine, GPUs and C listed")
    rk.add_argument("--rank-provisional", action="store_true",
                    help="with --rank-rule: where an engine has no admissible hour at a C, or a spread pair is not "
                         "admissible, use the inadmissible ones and label every value they touch provisional "
                         "(RANK_PROVISIONAL_RULE)")
    bud = parser.add_argument_group("budget mode (--budget)")
    bud.add_argument("--budget", type=Path, metavar="TABLE_JSON",
                     help="a saved table.json of this tool: write <out>/budget.json and budget.md, what each --target "
                          "row (every row when none is named) asks of one GPU (BUDGET_RULE)")
    bud.add_argument("--acceptance", type=float,
                     help="with --budget (required): tokens accepted per speculative round, the scenario's forced length")
    bud.add_argument("--prefill-rate", action="append", default=[], metavar="NAME=TOK_S",
                     help="with --budget: a layout's prefill tokens per second per GPU; adds the share of each second "
                          "its prefill takes and the decode round left (repeatable)")
    args = parser.parse_args(argv)
    if args.budget and (args.position or args.context or args.curve):
        parser.error("--budget takes a table.json and --target, not --position, --curve or --context")
    if (args.prefill_rate or args.acceptance is not None) and not args.budget:
        parser.error("--acceptance and --prefill-rate need --budget")
    if args.budget and args.acceptance is None:
        parser.error("--budget needs --acceptance (the scenario's forced acceptance length)")
    if args.acceptance is not None and args.acceptance <= 0:
        parser.error("--acceptance must be positive")
    if (args.target or args.context) and args.position and not args.budget:
        args.curve = True  # targets and context rows are judged only on the curve: naming one asks for it
    if (args.context and not args.curve) or (args.target and not (args.curve or args.budget)):
        parser.error("--target and --context need --curve")
    if (args.out_of_scope or args.pending) and not args.cells:
        parser.error("--out-of-scope and --pending need --cells")
    if args.profile_cut_over and not args.profile_cut_s:
        parser.error("--profile-cut-over needs --profile-cut-s")
    if args.samples and not args.admission_from:
        parser.error("--samples needs --admission-from")
    if args.admission_kv_table and not args.admission_from:
        parser.error("--admission-kv-table needs --admission-from")
    if args.curve_config and not args.curve:
        parser.error("--curve-config needs --curve")
    if (args.rank_reference_point or args.rank_spread or args.rank_row or args.rank_provisional) and not args.rank_rule:
        parser.error("--rank-reference-point, --rank-spread, --rank-row and --rank-provisional need --rank-rule")
    if args.rank_rule and not args.position:
        parser.error("--rank-rule needs --position (the table of published rows) and the target's --point hours")
    if args.rank_rule and not args.rank_reference_point:
        parser.error("--rank-rule needs --rank-reference-point (the reference engine's hours)")
    if args.rank_rule:
        parse_rank_spreads(args.rank_spread)  # refused before any point is read
    if args.budget:
        return run_budget(args)
    sys.path.insert(0, str(args.inferencex.resolve()))
    sys.dont_write_bytecode = True
    if args.position:
        if not args.point or not args.toolkit:
            parser.error("--position needs --point and --toolkit")
        if args.dataset is None or args.min_benchmark_duration_s is None or args.min_repetitions is None:
            parser.error("--position needs the scenario: --dataset, --min-benchmark-duration-s and --min-repetitions")
        return run_position(args)
    missing = [f"--{n.replace('_', '-')}" for n in ("model", "model_key", "hardware", "precision")
               if not getattr(args, n)]
    if missing:
        parser.error("table mode needs " + ", ".join(missing))
    if args.srt_slurm and not args.bind_at_producer:
        parser.error("--srt-slurm needs --bind-at-producer")
    if args.as_of is not None:
        try:
            if datetime.strptime(args.as_of, "%Y-%m-%d").date().isoformat() != args.as_of:
                raise ValueError(args.as_of)
        except ValueError:
            parser.error(f"--as-of {args.as_of}: not a YYYY-MM-DD date")
    return run_table(args)


def matrix_index(revision, model_key: str, precision: str, hardware: str) -> dict:
    """A revision's matrix points of the model (published_curve.points: its own generator), their amd-master entry
    names, and the two lookups a row binds through: by (framework, recipe fingerprint, conc) and by layout."""
    from infx.results.published_curve import points

    matrix = points(revision, [model_key], precision, hardware)
    exact, by_layout = {}, {}
    for p in matrix:
        exact[recipe_key(p)] = p
        if "prefill" in p:
            k = layout_key(p["framework"], (p["prefill"]["tp"], p["decode"]["tp"]),
                           (p["prefill"]["ep"], p["decode"]["ep"]), p["decode"].get("dp-attn"),
                           p.get("kv-offloading"), p.get("spec-decoding"), p["conc"], True)
        else:
            k = layout_key(p["framework"], p["tp"], p["ep"], p.get("dp-attn"),
                           p.get("kv-offloading"), p.get("spec-decoding"), p["conc"], False)
        by_layout.setdefault(k, p)
    return {"revision": revision, "matrix": matrix, "exact": exact, "by_layout": by_layout,
            "entries": entry_keys(revision, [model_key], precision, hardware)}


def bind_row(r: dict, index: dict) -> tuple[dict | None, str]:
    """The matrix point of ``index`` a published row binds to and how: "exact" (framework, recipe fingerprint and
    concurrency), else "layout" (framework, TP, EP, DP attention, KV offload, spec method, concurrency, disagg),
    else (None, "none")."""
    p = index["exact"].get((r["framework"], r.get("recipe_fingerprint"), int(r["conc"])))
    if p is not None:
        return p, "exact"
    kv, spec = (r.get("metrics") or {}).get("kv_offloading"), r.get("spec_method")
    if r.get("disagg"):
        k = layout_key(r["framework"], (r["prefill_tp"], r["decode_tp"]), (r["prefill_ep"], r["decode_ep"]),
                       r.get("decode_dp_attention"), kv, spec, r["conc"], True)
    else:
        k = layout_key(r["framework"], r["prefill_tp"], r["prefill_ep"], r.get("prefill_dp_attention"), kv, spec,
                       r["conc"], False)
    p = index["by_layout"].get(k)
    return (p, "layout") if p is not None else (None, "none")


# The srt-slurm submodule's path in an InferenceX commit: nested under inferencex-e2e/ since the layout migration.
SRT_SLURM_PATHS = ("inferencex-e2e/utils/srt-slurm", "utils/srt-slurm")


def has_commit(repo: Path, commit: str) -> bool:
    return git(repo, "cat-file", "-e", f"{commit}^{{commit}}").returncode == 0


def submodule_pin(repo: Path, rev: str, paths: tuple[str, ...] = SRT_SLURM_PATHS,
                  check: bool = True) -> tuple[str | None, str | None]:
    """(path, commit) of the srt-slurm submodule REV of REPO pins: the first gitlink `git ls-tree REV -- PATHS` lists
    (PATHS relative to REPO), (None, None) without one. A producing commit (SRT_SLURM_PATHS; a failed ls-tree
    raises) and the --inferencex checkout (checkout_commits: utils/srt-slurm, unchecked) both read the pin here."""
    listing = git(repo, "ls-tree", rev, "--", *paths, check=check).stdout
    for line in listing.splitlines():
        meta, path = line.split("\t", 1)
        mode, kind, sha = meta.split()
        if kind == "commit":
            return path, sha
    return None, None


def archive_into(repo: Path, commit: str, dest: Path) -> None:
    """`git archive COMMIT` of REPO unpacked into DEST (tarfile's "data" filter: no links out of DEST)."""
    import tarfile

    dest.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(["git", "-C", str(repo), "archive", "--format=tar", commit],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    with proc.stdout, proc.stderr:
        try:
            with tarfile.open(fileobj=proc.stdout, mode="r|") as tar:
                tar.extractall(dest, filter="data")
        except tarfile.ReadError:
            pass  # git wrote no archive: its exit status and message below say why
        err = proc.stderr.read().decode(errors="replace").strip()
    if proc.wait():
        raise SystemExit(f"git archive {commit} in {repo} failed: {err}")


def srt_slurm_repo(clone: Path, path: str, given: Path | None) -> Path | None:
    """The srt-slurm clone to archive the pinned commit from: --srt-slurm, else the clone's initialized submodule."""
    if given is not None:
        return given
    sub = clone / path
    return sub if (sub / ".git").exists() else None


def producer_tree(clone: Path, commit: str, srt_slurm: Path | None, dest: Path) -> dict:
    """COMMIT of the InferenceX CLONE as a tree in DEST: `git archive` of the commit and, at the path its gitlink
    names, `git archive` of the srt-slurm commit it pins (from SRT_SLURM, else the clone's initialized submodule).
    Returns {"commit", "root" (the inferencex-e2e directory, or DEST for the flat layout), "srt_slurm_path",
    "srt_slurm_commit"}. Refused when the srt-slurm clone lacks the pinned commit."""
    archive_into(clone, commit, dest)
    path, pinned = submodule_pin(clone, commit)
    if pinned is not None:
        repo = srt_slurm_repo(clone, path, srt_slurm)
        if repo is None or not has_commit(repo, pinned):
            raise SystemExit(f"--bind-at-producer: InferenceX {commit} pins srt-slurm {pinned} at {path}, which "
                             f"{'no srt-slurm clone holds (give --srt-slurm)' if repo is None else f'{repo} lacks'}"
                             f" (git -C <srt-slurm clone> fetch origin {pinned})")
        archive_into(repo, pinned, dest / path)
    nested = dest / "inferencex-e2e"
    return {"commit": commit, "root": nested if nested.is_dir() else dest, "srt_slurm_path": path,
            "srt_slurm_commit": pinned}


# Run in a producing commit's own tree (cwd and PYTHONPATH its root): reader_selectors with that commit's
# published_curve.variant resolves each point's srt-slurm variant, as that commit's launcher selected it. Exit 3 when
# the commit has no variant() to call. argv: tree root, points JSON, selectors JSON (written), this tool's directory.
VARIANT_SCRIPT = """
import json, sys
from pathlib import Path
try:
    from infx.matrix.revision import Revision
    from infx.results.published_curve import variant  # noqa: F401 - only whether it exists
except ImportError as error:
    print(error, file=sys.stderr)
    raise SystemExit(3)
sys.path.append(sys.argv[4])
from reference_table import reader_selectors
selectors = reader_selectors(Revision(Path(sys.argv[1])), json.loads(Path(sys.argv[2]).read_text()))
Path(sys.argv[3]).write_text(json.dumps(selectors))
"""


def reader_selectors(revision, points: list[dict]) -> list[str]:
    """Each point's variant selector by the importable published_curve.variant: the reader's (--inferencex) in this
    process, a producing commit's own in own_selectors' VARIANT_SCRIPT; "unresolved: <error>" where it raises."""
    from infx.results.published_curve import variant

    out = []
    for p in points:
        try:
            out.append(variant(revision, p)["selector"])
        except Exception as error:  # the owner raises several types; record why
            out.append(f"unresolved: {type(error).__name__}: {error}")
    return out


def own_selectors(root: Path, points: list[dict], scratch: Path) -> list[str] | None:
    """Each point's variant selector by the producing commit's own published_curve.variant (VARIANT_SCRIPT in a
    subprocess rooted at its tree); None when that commit has no variant() (the reader's resolves instead)."""
    scratch.mkdir(parents=True, exist_ok=True)
    given, got = scratch / "points.json", scratch / "selectors.json"
    given.write_text(json.dumps(points))
    env = {k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "LANG", "TMPDIR")}
    env.update(PYTHONPATH=str(root), PYTHONDONTWRITEBYTECODE="1", INFERENCEX_REPOSITORY_ROOT=str(root))
    run = subprocess.run([sys.executable, "-B", "-c", VARIANT_SCRIPT, str(root), str(given), str(got),
                          str(Path(__file__).resolve().parent)], cwd=root, env=env, capture_output=True, text=True,
                         check=False)
    if run.returncode == 3:
        return None
    if run.returncode:
        raise SystemExit(f"variant resolution at {root} failed ({run.returncode}): {run.stderr.strip()[-2000:]}")
    return json.loads(got.read_text())


class ProducerIndexes:
    """--bind-at-producer: each producing commit's matrix index, built once from producer_tree in a temporary
    directory kept until close(). A commit the clone lacks is fetched with InferenceX's own
    published_curve.fetch_commit (by id, else its pull request's head); one still missing binds its rows "none"."""

    def __init__(self, clone: Path, srt_slurm: Path | None, model_key: str, precision: str, hardware: str):
        import tempfile

        self.clone, self.srt_slurm = clone.resolve(), srt_slurm.resolve() if srt_slurm else None
        self.args = (model_key, precision, hardware)
        self.temp = tempfile.TemporaryDirectory(prefix="reference-table-producers-")
        self.cache: dict[str, dict] = {}

    def get(self, commit: str, pull: str | None) -> dict:
        """{"index", "tree"} for COMMIT, or {"error": reason}."""
        if commit in self.cache:
            return self.cache[commit]
        from infx.matrix.revision import Revision
        from infx.results.published_curve import INFERENCEX, fetch_commit

        fetched = not has_commit(self.clone, commit)
        if fetched and (error := fetch_commit(self.clone, INFERENCEX, commit, pull)):
            self.cache[commit] = {"error": f"producer commit not in {self.clone} and not fetchable: {error}"}
            return self.cache[commit]
        tree = producer_tree(self.clone, commit, self.srt_slurm, Path(self.temp.name) / commit)
        tree["fetched"] = fetched
        self.cache[commit] = {"tree": tree, "index": matrix_index(Revision(tree["root"]), *self.args)}
        return self.cache[commit]

    def close(self) -> None:
        self.temp.cleanup()


def checkout_commits(inferencex: Path) -> tuple[str | None, str | None]:
    """(HEAD, pinned srt-slurm commit) of the --inferencex checkout when it is a Git work tree, else (None, None)."""
    head = git(inferencex, "rev-parse", "HEAD")
    if head.returncode:
        return None, None
    return head.stdout.strip(), submodule_pin(inferencex, "HEAD", ("utils/srt-slurm",), check=False)[1]


def run_table(args) -> int:
    """Table mode: read (or --replay) the API and bind each published row to a matrix point: of the --inferencex
    checkout, or with --bind-at-producer of the row's own producing commit."""
    from infx.klaud.api import fetch
    from infx.matrix.revision import Revision
    from infx.results.published_curve import producer, run_dates
    from infx.results.published_metrics import interactivity, physical_gpus

    responses = Responses(args.replay)
    read_at = responses.index["read_at"] if args.replay else datetime.now(UTC).isoformat(timespec="seconds")
    bench = fetch("benchmarks", model=args.model, opener=responses.opener,
                  **({"date": args.as_of, "exact": False} if args.as_of else {}))
    rows = [r for r in bench.payload if r.get("hardware") == args.hardware]
    infos = {}
    for day in sorted({d for r in rows for d in run_dates(r)}):
        infos[day] = fetch("workflow-info", date=day, benchmark_type="agentic_traces",
                           opener=responses.opener).payload
    checkout_head, checkout_srt = checkout_commits(args.inferencex)
    checkout = {"index": None, "tree": {"commit": checkout_head, "srt_slurm_commit": checkout_srt,
                                        "root": args.inferencex, "checkout": True}}

    def checkout_index() -> dict:
        if checkout["index"] is None:
            checkout["index"] = matrix_index(Revision(args.inferencex), args.model_key, args.precision,
                                             args.hardware)
        return checkout

    producers = (ProducerIndexes(args.bind_at_producer, args.srt_slurm, args.model_key, args.precision,
                                 args.hardware) if args.bind_at_producer else None)
    used: dict[int, set[str]] = {}  # id(index) -> frameworks of the rows bound at it
    indexes: dict[int, dict] = {}
    bound_points: list[tuple[int, int, int]] = []  # (table position, id(index), id(point))
    table = []
    try:
        for r in sorted(rows, key=lambda r: (r["framework"], physical_gpus(r) or 0, layout(r), int(r["conc"]))):
            m = r.get("metrics") or {}
            prod = producer(r, infos)
            note = None
            if producers is None:
                at = checkout_index()
            elif prod.get("commit"):
                at = producers.get(prod["commit"], prod.get("pull"))
                if "error" in at:
                    note, at = at["error"], None
            else:
                note = f"no producer commit ({prod.get('unbound')}): bound at the --inferencex checkout"
                at = checkout_index()
            p, bind = None, "none"
            if at is not None:
                index = at["index"]
                p, bind = bind_row(r, index)
                indexes[id(index)] = at
                used.setdefault(id(index), set()).add(r["framework"])
                if p is not None:
                    index.setdefault("used", {})[id(p)] = p
                    bound_points.append((len(table), id(index), id(p)))
            tree = (at or {}).get("tree") or {}
            spec = r.get("spec_method")
            itl = lambda name: round(m[name] * 1000, 3) if isinstance(m.get(name), (int, float)) else None
            intv = lambda pct: round(v, 2) if (v := interactivity(r, pct)) else None
            entries = at["index"]["entries"] if at is not None else {}
            table.append({
                "id": r["id"], "engine": r["framework"], "image": r.get("image"), "layout": layout(r),
                "gpus": physical_gpus(r), "scenario": "AgentX agentic-coding (agentic_traces)"
                if r.get("benchmark_type") == "agentic_traces" else f"{r.get('isl')}/{r.get('osl')}",
                "conc": int(r["conc"]), "tput_per_gpu": m.get("tput_per_gpu"),
                "output_tput_per_gpu": m.get("output_tput_per_gpu"),
                "intvty_p90": intv("p90"), "intvty_median": intv("median"),
                "p90_intvty_field": m.get("p90_intvty"), "median_intvty_field": m.get("median_intvty"),
                "ttft_p90_s": m.get("p90_ttft"), "ttft_median_s": m.get("median_ttft"),
                "itl_p90_ms": itl("p90_itl"), "itl_median_ms": itl("median_itl"),
                "full_response_itl_p90_ms": itl("p90_full_response_itl"),
                "duration_s": m.get("duration_seconds"), "requests": m.get("total_requests_completed"),
                "server_gpu_cache_hit_rate": m.get("server_gpu_cache_hit_rate"),
                "spec": f"{spec}/{m.get('spec_algorithm')}/{m.get('spec_draft_model')}",
                "date": r.get("date"), "run_started_at": r.get("run_started_at"),
                "run_url": r.get("run_url"), "producer_commit": prod.get("commit"),
                "pull": prod.get("pull"),
                "matrix_entry": entries.get(recipe_key(p)) if p else None,
                "matrix_exp_name": p.get("exp-name") if p else None,
                "srt_recipe": p.get("srt-recipe") if p else None, "variant_selector": None,
                "variant_code": None, "bind": bind, "bound_commit": tree.get("commit"), "srt_slurm_commit": tree.get("srt_slurm_commit"),
                "bind_note": note, "head_fingerprint": p.get("recipe-fingerprint") if p else None,
                "row_fingerprint": r.get("recipe_fingerprint"), "source_url": bench.url,
                "read_at": read_at,
            })
        # Each bound point's srt-slurm variant: a producing commit's own variant() resolves its points (the reader's
        # point_environment may expect matrix fields an older generator does not write); the checkout's, the reader.
        for n, (key, at) in enumerate(indexes.items()):
            index, tree = at["index"], at["tree"]
            chosen = list(index.get("used", {}).values())
            found = None
            if not tree.get("checkout"):
                found = own_selectors(tree["root"], chosen, Path(producers.temp.name) / f"variant-{n}")
                code = f"producer {tree['commit']}"
            if found is None:
                found = reader_selectors(index["revision"], chosen)
                code = f"reader {checkout_head or args.inferencex}"
            index["selectors"] = {id(p): (sel, code) for p, sel in zip(chosen, found)}
        for row_at, key, point in bound_points:
            table[row_at]["variant_selector"], table[row_at]["variant_code"] = indexes[key]["index"]["selectors"][point]
        unpublished, revisions = [], []
        for key, at in indexes.items():
            index, tree = at["index"], at["tree"]
            frameworks = used[key] if producers is not None and not tree.get("checkout") else None
            unpublished += [
                {"framework": p["framework"], "exp_name": p.get("exp-name"), "conc": p["conc"],
                 "srt_recipe": p.get("srt-recipe"), "matrix_entry": index["entries"].get(recipe_key(p)),
                 "commit": tree.get("commit")}
                for p in index["matrix"] if id(p) not in index.get("used", {})
                and (frameworks is None or p["framework"] in frameworks)]
            revisions.append({"commit": tree.get("commit"), "srt_slurm_path": tree.get("srt_slurm_path"),
                              "srt_slurm_commit": tree.get("srt_slurm_commit"),
                              "checkout": bool(tree.get("checkout")), "fetched": tree.get("fetched"),
                              "matrix_points": len(index["matrix"]),
                              "rows": sum(1 for t in table if t["bound_commit"] == tree.get("commit"))})
    finally:
        if producers is not None:
            producers.close()
    args.out.mkdir(parents=True, exist_ok=True)
    responses.save(args.out / "responses", read_at)
    doc = {"read_at": read_at, "replayed_from": str(args.replay) if args.replay else None,
           "as_of": args.as_of, "source": {bench.url: bench.sha256}, "rows": table,
           "binding": {"mode": "producer commit" if producers is not None else "checkout",
                       "clone": str(args.bind_at_producer) if producers is not None else None,
                       "inferencex": str(args.inferencex), "inferencex_commit": checkout_head,
                       "revisions": revisions},
           "matrix_points_without_published_row": unpublished,
           "matrix_points": sum(r["matrix_points"] for r in revisions)}
    (args.out / "table.json").write_text(json.dumps(doc, indent=1) + "\n")
    with open(args.out / "table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(table)
    cols = ["id", "engine", "layout", "gpus", "conc", "tput_per_gpu", "output_tput_per_gpu",
            "intvty_p90", "intvty_median", "ttft_p90_s", "ttft_median_s", "itl_p90_ms",
            "itl_median_ms", "date", "matrix_entry", "variant_selector", "bind", "bound_commit"]
    md = io.StringIO()
    md.write("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n")
    for t in table:
        md.write("| " + " | ".join(cell(t[c]) for c in cols) + " |\n")
    (args.out / "table.md").write_text(md.getvalue())
    print(md.getvalue())
    counts = {k: sum(1 for t in table if t["bind"] == k) for k in ("exact", "layout", "none")}
    print(f"{len(table)} published rows ({', '.join(f'{n} {k}' for k, n in counts.items())}), bound "
          + (f"each at its producing commit ({len(revisions)} commits)" if producers is not None
             else f"at the checkout {checkout_head}")
          + f"; {len(unpublished)} matrix points without a published row; source {bench.url} sha256 {bench.sha256} "
          f"read {read_at}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
