#!/usr/bin/env python3
"""The step-kind proxy: a TokenSpeed server driven through the step kinds of a step-proxy spec, without a serving
load's warm-up, its time per step kind read from the server log, and a fix's full-run throughput change estimated
from the kinds' shares.

A step-proxy spec (`step-proxy-spec/1`, SPEC_KEYS / KIND_KEYS) describes a full run's step kinds: per kind its type
(mixed: decode rows beside a prompt chunk; decode: decode rows only; prefill: a prompt chunk only), its share of rank
time, the decode requests per attention-DP rank and their KV context, the prompt tokens a round computes, the prompt
length and prefix-cache hit share of the prompts it prefills, and its measured step time. The ranks step in lockstep,
so a round lasts as long as its busiest rank: a kind's decode_requests_by_rank (optional; e2e_decompose.py
--step-kinds writes it) gives the decode requests of each rank, busiest first, and the proxy puts entry i on rank i
(kind_decode_by_rank); without it every rank gets decode_requests_per_rank. A mixed kind's extend_by_rank (optional;
e2e_decompose.py --step-kinds-split-extend writes it) marks, in the same busiest-first order, the ranks that carry a
prompt chunk (1) and those that only decode (0): a prefill policy that lets each rank extend when it has a prompt (the
prefill-delay gate off) runs rounds in which the light ranks decode beside the others' chunks (kind_extend_by_rank);
without it every rank of a mixed kind extends.

usage: step_proxy.py scale SPEC --dp N --ep N --gpus N --out FILE [--uniform] [--kinds NAME,NAME]
           the spec on another layout: per-rank values are kept (a kind is per rank), decode_requests_by_rank is
           resampled to the new rank count (resample_profile: the busiest and least busy rank kept, linear between),
           the layout is replaced and the source named (scaled_from); e.g. a DEP8 spec as a DP4EP4 screen
       step_proxy.py plan SPEC [--context-tol 0.10] [--min-rounds 200] [--min-hold-seconds 20]
                    [--max-hold-seconds 90] [--establish-rounds 5] [--fill-tokens-per-s N]
                    [--stream-inflight N|auto [--round-budget N]]
                    [--prefill-gate --gate-interval N [--gate-held-step-ms MS]]
           the run plan (plan()) as JSON: the decode-request groups (kinds whose decode context is within
           --context-tol share one group of distinct requests, sized per rank by its largest kind), the order of the
           kinds, the stream of each kind with prompt tokens, the prompt tokens filled on the busiest rank, and
           time_estimate: per kind establish (--establish-rounds) and hold (--min-rounds at the spec's measured
           median step, at least --min-hold-seconds, at most --max-hold-seconds) and the fill at --fill-tokens-per-s
           a rank (default: the spec's prompt-only full-budget round, decode_rows_log_model); ramps, the bank and
           routing are not estimated; with --stream-inflight, stream_admission: per prompt-carrying kind and rank
           the requests drive keeps in flight and the prompt tokens they queue against the kind's target; with
           --prefill-gate --gate-interval N (drive's --prefill-gate on a server with --prefill-attempt-interval N),
           a mixed or prefill kind counts one round in N + 1 (GATE_ESTIMATE_RULE): its establish and hold take
           N + 1 rounds a matched round, the prompt-carrying one at its own median step and N decode-only rounds the
           gate holds at --gate-held-step-ms (default: the median step of the spec's decode kind nearest in decode
           requests and context, gate_held_step), before the --max-hold-seconds cap
       step_proxy.py drive --spec SPEC --out DIR --tokenizer DIR (--corpus PATH [--corpus PATH ...] | --bank agentx)
                    [--model NAME] [--kinds NAME,NAME] (only these kinds of the spec are filled and held)
                    [--no-fill] (no fill phase: a build whose prefix cache keeps none of the filled prompts)
                    [--prefill-gate] [--stream-inflight N|auto]
                    [--profile-activities A,B --profile-dir DIR] (a server profile framing the ramps and kinds)
                    [--base-url URL] [--log SERVER_STDERR_LOG] [options]
           runs the plan against a running server (manage_server.py run --measure gives SERVER_BASE_URL and
           MANAGE_SERVER_STATE_FILE, whose stderr_log is the default --log; the server must log every round:
           --decode-log-interval 1, amd-tracking RECIPE_DECODE_LOG_INTERVAL=1), in phases written to DIR/phases.json:
           route   one probe request at a time with X-Correlation-ID candidates until every attention-DP rank has
                   one (the rank is the one whose batch line the probe made); TokenSpeed's recipes with
                   RECIPE_SESSION_AFFINITY=correlation-id start SMG with --policy consistent_hashing
                   --routing-key-headers x-correlation-id, which keeps every request carrying one ID on the rank
                   its hash picks, so every later request of a rank carries that rank's ID
           fill    every distinct prompt of the plan, sent once with max_tokens 1 (prefill only), so the prefix
                   cache holds its pages: each group's decode requests (one distinct prompt each: the sparse
                   attention and the CSA2 indexer read each request's own KV pages, so requests that shared pages
                   could run cache-resident and faster than a full run) and each mixed or prefill kind's shared
                   prefix of hit x prompt tokens (one per rank), or, for kinds whose spec lists a
                   prefill_request_sample (e2e_decompose.py --step-kinds-request-sample), one stream base per rank
                   as long as the largest cached prefix drawn
           per group: ramp  the group's decode requests (streamed, ignore_eos, temperature 0, max_tokens
                   --max-tokens) re-sent with the filled prompts (prefix-cache hits: only the last partial page is
                   prefilled), until every rank's Decode lines hold them
           per kind, largest decode count first: on each rank the decode requests beyond the kind's are cancelled
                   (the client closes the stream; the server aborts the request) or the missing ones added from the
                   group's filled prompts (kind_decode_by_rank), a mixed or prefill kind's stream starts (per
                   extending rank, kind_extend_by_rank, --stream-inflight requests in flight, max_tokens 1, so every
                   round of every extending rank has a prompt chunk and the others only decode; --stream-inflight
                   auto: per kind and rank as many as queue the kind's prompt target, stream_inflight_by_rank,
                   recorded as the phase's stream inflight_by_rank): with a prefill_request_sample (unless
                   --stream-median), rank r's n-th request takes entry
                   r + n x ranks's [prompt, cached] (entries above --stream-max-prompt dropped): the first `cached`
                   tokens of the rank's stream base (none below 64) and a distinct rest, so its chunks run at the
                   positions the full run's did (a cold prompt from 0, a warm one from its cached prefix); else
                   each request is the rank's cached prefix plus a distinct suffix of (1 - hit) x prompt tokens; then
                   establish  until each rank's last --establish-rounds rounds match the kind (round_matches; a
                              build serving another chunk than the spec's gives it as --round-budget, so a mixed
                              rank's prompt target is that budget less its verify rows; recorded in phases.json and
                              read by measure). A server running the prefill-delay gate (--prefill-attempt-interval
                              N, e.g. DEP8 C=1024's gate 16 with --prefill-single-round) extends on one round in
                              N + 1, every other round decode-only on every rank: --prefill-gate leaves those rounds
                              out of a mixed or prefill kind's rounds (gate_held, kind_rounds; recorded in
                              phases.json and read by measure), so the kind is its prompt-carrying rounds, as
                              e2e_decompose.py --step-kinds counts a gated hour's; without it such a kind never
                              establishes (r2-proxy-fix: main 2e9b2d76, 16 of 17 rounds line-Decode)
                   hold       until each rank has --min-rounds matched rounds and --min-hold-seconds passed, or
                              --max-hold-seconds passed: the kind's window
           profile with --profile-activities A,B --profile-dir DIR: POST /start_profile {"activities": [A, B],
                   "output_dir": DIR} once the fill is done and /stop_profile after the last kind, on every exit
                   (setup phases profile:start, profile:stop, the latter listing DIR's files), so the profile covers
                   the ramps and held kinds, not the fill; e.g. EXPERT_LOAD on a server started with
                   --expert-distribution-recorder-mode stat writes one *.expert-load.pt a rank. A start other than
                   HTTP 200 ends the drive; a failed stop is an error of the run (exit 1). The calls are
                   serving/server_profile.py's (manage_server.py run --server-profile posts the same)
           and then writes DIR/proxy.json (measure). Prompts are text: a bracketed key line, then tokens of the
           token bank decoded back to text; the key makes every prompt's first page distinct. --bank picks the bank:
           source  (default) the --corpus files (*.md *.py *.rs *.txt below a directory, in sorted order, up to
                   --corpus-max-bytes, encoded once with the tokenizer.json of --tokenizer), one contiguous slice
                   starting at an offset the key's hash picks
           agentx  the content an AgentX load sends (expert routing depends on content): AIPerf's coding corpus,
                   the tool pool its CodingContentGenerator builds with the checkpoint's tokenizer (agentx-harness,
                   InferenceX's AgentX client; RNG seed --bank-seed), composed as AIPerf composes a
                   semianalysis_cc_traces_weka prompt from its hash blocks (default_block_size 64): blocks of
                   --bank-block-tokens tokens, each the tokenizer's block-separation token (BOS) and tokens from a
                   pool offset the key's and block's hash picks (agentx_pool, compose_blocks); --corpus is not read
       step_proxy.py measure --spec SPEC --log LOG (--phases PHASES_JSON | --window KIND=START,END ... [--round-budget N]
                    [--prefill-gate] [--establish-rounds N]) [--run-json RUN_JSON] [--lease-record DIR] [--lag 1]
                    [--out FILE]
           per kind window of PHASES_JSON, the server log's rounds (batch_log.round_rows, every round logged) of
           every rank, timed as batch_log.dp_rounds times them (--lag 1, batch_log.ROUND_LAG: a round's time is the gap
           after the next round's dispatch, as e2e_decompose.py --step-kinds times the spec's), each checked against the kind (round_matches: line kind, decode rows, prompt tokens, decode
           context and lockstep peers, within TOLERANCES; drive's or measure's --prefill-gate leaves out the rounds
           the gate held, gate_held_rounds), and over the matched rounds of all ranks the step time
           p10 / median / p90 / mean (ms), with the matched fraction per rank, the composition achieved (and with
           --establish-rounds N, established_utc: when drive's establish rule first held over the window) and the
           wall time of every phase; --run-json (manage_server.py run.json: server start to its first client = load)
           and --lease-record (board/leased-job.sh's record: lock-requested-utc to times.txt lock_acquired_utc =
           lease wait; the record dir is the latest lease's, an earlier lease of a re-queued record dir is its
           lease-<UTC>/ subdirectory) add the job's own phases
       step_proxy.py estimate --spec SPEC (--before PROXY_JSON ... --after PROXY_JSON ... | --speedup KIND=S ...)
                    [--touches KIND ...] [--stat median] [--json]
           a fix's estimated full-run throughput change, estimate(): 1 / (1 - sum over the kinds k it touches of
           share_of_rank_time_k x (1 - 1 / s_k)), s_k = kind k's proxy step time before / after (median over a
           side's runs of each run's --stat); the kinds touched are --touches, else every kind with a speedup;
           with two or more runs on a side, the range from the runs' spread (s_k from the slowest before over the
           fastest after, and the reverse); --merge SMALL=PARENT counts a kind the runs did not drive at its own
           share with PARENT's speedup; a side given as `spec` is the spec's own measured_step_ms (--before spec
           --after RUN: how far a proxy run's kinds land from the full run, weighed as one throughput ratio)

The proxy's step times are screens, never a serving point. Every attention-DP round of TokenSpeed with expert
parallelism runs the MoE token exchange across all EP ranks in lockstep, so a kind's step time is the full layout's
only on the full layout; a scaled spec (scale) gives a screen of per-rank work.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import datetime as dt
import glob
import hashlib
import http.client
import importlib.util
import json
import os
import socket
import statistics
import sys
import threading
import time
import urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import batch_log  # noqa: E402
from batch_log import parse_time, percentile  # noqa: E402

# The profile's control calls live once, in serving/server_profile.py (manage_server.py run --server-profile posts
# them too); loaded by path, so serving/ does not join this tool's import path.
_SP_SPEC = importlib.util.spec_from_file_location(
    "server_profile", os.path.join(HERE, os.pardir, os.pardir, "serving", "server_profile.py"))
server_profile = importlib.util.module_from_spec(_SP_SPEC)
_SP_SPEC.loader.exec_module(server_profile)

SPEC_SCHEMA = "step-proxy-spec/1"
SPEC_KEYS = ("schema", "engine", "commit", "configuration", "configuration_sha256", "layout", "chunk_tokens",
             "acceptance_forced", "verify_rows_per_request", "sources", "coverage", "lockstep", "kinds")
KIND_KEYS = ("name", "type", "share_of_rank_time", "rounds_per_rank", "decode_requests_per_rank",
             "decode_requests_per_rank_p10_p90", "decode_context_tokens", "decode_context_tokens_p10_p90",
             "prefill_tokens_per_step", "prefill_requests_per_step", "prefill_prompt_tokens",
             "prefill_prefix_hit_share", "measured_step_ms")
KIND_TYPES = ("mixed", "decode", "prefill")
LINE_KIND = {"mixed": "Mix", "decode": "Decode", "prefill": "Prefill"}

# Composition a round must have to count as its kind (round_matches). decode rows: |rows - D| <= max(abs, rel x D),
# D the rank's (kind_target); prompt tokens (mixed, prefill): |tokens - P| <= rel x P, P the rank's; decode context
# (Decode lines' avg_seq_len): |context - L| <= rel x L; lockstep: every other rank has a line of the same kind in the
# round (mixed, prefill) or no other rank a Prefill/Mix line (decode).
TOLERANCES = {"decode_rows_rel": 0.10, "decode_rows_abs": 2, "prompt_tokens_rel": 0.25, "context_rel": 0.15,
              "peer_tol_ms": 20.0}
RESULT_SCHEMA = "step-proxy-result/1"
PHASES_SCHEMA = "step-proxy-phases/1"


# ------------------------------------------------------------------------------------------------ spec and plan

def load_spec(path):
    with open(path) as fh:
        spec = json.load(fh)
    check_spec(spec, path)
    return spec


def check_spec(spec, where="spec"):
    if spec.get("schema") != SPEC_SCHEMA:
        raise SystemExit(f"{where}: schema {spec.get('schema')!r}, expected {SPEC_SCHEMA!r}")
    missing = [k for k in SPEC_KEYS if k not in spec]
    if missing:
        raise SystemExit(f"{where}: missing {missing}")
    names = set()
    for k in spec["kinds"]:
        km = [x for x in KIND_KEYS if x not in k]
        if km:
            raise SystemExit(f"{where}: kind {k.get('name')!r} misses {km}")
        if k["type"] not in KIND_TYPES:
            raise SystemExit(f"{where}: kind {k['name']}: type {k['type']!r} not in {KIND_TYPES}")
        if k["name"] in names:
            raise SystemExit(f"{where}: kind {k['name']} given twice")
        names.add(k["name"])
        if k["type"] != "decode" and not k["prefill_tokens_per_step"]:
            raise SystemExit(f"{where}: kind {k['name']} ({k['type']}) has no prefill_tokens_per_step")
        if k["type"] == "prefill" and k["decode_requests_per_rank"]:
            raise SystemExit(f"{where}: prefill kind {k['name']} has decode requests (a mixed kind)")
        prof = k.get("decode_requests_by_rank")
        if prof is not None:
            if len(prof) != int(spec["layout"]["dp"]) or any(x < 0 for x in prof) or list(prof) != sorted(prof, reverse=True):
                raise SystemExit(f"{where}: kind {k['name']}: decode_requests_by_rank {prof} is not one non-negative "
                                 f"count per rank of layout dp={spec['layout']['dp']}, busiest first")
            if k["type"] == "prefill" and any(prof):
                raise SystemExit(f"{where}: prefill kind {k['name']} has decode requests on a rank")
            if k["type"] != "prefill" and int(round(prof[-1])) < 1:
                raise SystemExit(f"{where}: kind {k['name']}: a rank without decode requests logs no Decode/Mix line "
                                 "the proxy can match; give every rank at least 1")
        ext = k.get("extend_by_rank")
        if ext is not None:
            if k["type"] != "mixed" or len(ext) != int(spec["layout"]["dp"]) or any(x not in (0, 1) for x in ext) \
                    or not any(ext):
                raise SystemExit(f"{where}: kind {k['name']}: extend_by_rank {ext} is not one 0/1 per rank of layout "
                                 f"dp={spec['layout']['dp']} with at least one 1, on a mixed kind")
            if k.get("extend_ranks") is not None and k["extend_ranks"] != sum(ext):
                raise SystemExit(f"{where}: kind {k['name']}: extend_ranks {k['extend_ranks']} is not the "
                                 f"{sum(ext)} ranks extend_by_rank marks")
    shares = sum(k["share_of_rank_time"] for k in spec["kinds"])
    if shares > 1.0 + 1e-6:
        raise SystemExit(f"{where}: kind shares sum to {shares} > 1")
    return spec


# A mixed or prefill kind's prompt stream needs its prompt length and prefix hit share. e2e_decompose.py --step-kinds
# takes them from request spans (--step-kinds-spans) or, with --step-kinds-finished-fallback, from the window's
# finished requests; a run with neither leaves them null. Such a spec still serves measure, estimate and scale (they
# read shares and step times only), but a plan (plan, drive) has no prompt to send: PROMPT_RULE.
PROMPT_RULE = ("give e2e_decompose.py --step-kinds-spans OTLP_JSONL, or --step-kinds-finished-fallback for a run "
               "without request spans, so the kind takes a prompt length and prefix hit share")


def kinds_without_prompt(spec):
    """The names of the spec's mixed and prefill kinds whose prefill_prompt_tokens or prefill_prefix_hit_share is
    null (PROMPT_RULE)."""
    return [k["name"] for k in spec["kinds"] if k["type"] != "decode" and
            (k.get("prefill_prompt_tokens") is None or k.get("prefill_prefix_hit_share") is None)]


def check_prompts(spec, where="spec"):
    missing = kinds_without_prompt(spec)
    if missing:
        raise SystemExit(f"{where}: kinds {missing} have no prefill_prompt_tokens or prefill_prefix_hit_share, so "
                         f"the plan has no prompt stream for them: {PROMPT_RULE}")
    return spec


def resample_profile(prof, n):
    """A busiest-first per-rank profile of m ranks on n ranks: position i takes the profile at i x (m-1)/(n-1),
    linear between neighbours (the busiest and the least busy rank are kept)."""
    m = len(prof)
    if m == n:
        return list(prof)
    if n == 1:
        return [prof[0]]
    out = []
    for i in range(n):
        x = i * (m - 1) / (n - 1)
        lo = int(x)
        hi = min(lo + 1, m - 1)
        out.append(round(prof[lo] + (prof[hi] - prof[lo]) * (x - lo), 1))
    return out


def scale_spec(spec, dp, ep, gpus, source=None, uniform=False, kinds=None):
    """The spec on another layout (per-rank values kept, rank profiles resampled); uniform drops every kind's
    decode_requests_by_rank, so each rank gets the kind's decode_requests_per_rank (the median rank's): the
    composition a build that does not pin a request to a rank (its requests spread evenly over the ranks) can hold;
    kinds keeps only the named kinds (their shares unchanged)."""
    out = json.loads(json.dumps(spec))
    out["scaled_from"] = {"layout": spec["layout"], "source": source,
                          "rule": "per-rank values kept; decode_requests_by_rank resampled to the new rank count "
                                  "(busiest and least busy kept); layout replaced (a screen of per-rank work)"
                                  + ("; uniform: every rank at the kind's decode_requests_per_rank" if uniform else "")
                                  + (f"; kinds kept: {','.join(kinds)}" if kinds else "")}
    out["layout"] = {"dp": dp, "ep": ep, "gpus": gpus}
    if kinds:
        unknown = sorted(set(kinds) - {k["name"] for k in out["kinds"]})
        if unknown:
            raise SystemExit(f"scale --kinds: {unknown} not in the spec")
        out["kinds"] = [k for k in out["kinds"] if k["name"] in kinds]
    for k in out["kinds"]:
        if uniform:
            k.pop("decode_requests_by_rank", None)
        elif k.get("decode_requests_by_rank"):
            k["decode_requests_by_rank"] = resample_profile(k["decode_requests_by_rank"], dp)
        if k.get("extend_by_rank") and len(k["extend_by_rank"]) != dp:
            # the same share of extending ranks, at the positions the profile resamples to (at least one)
            ext = k["extend_by_rank"]; n = max(1, min(dp, int(round(sum(ext) * dp / len(ext)))))
            pos = resample_profile([float(x) for x in ext], dp)
            top = sorted(range(dp), key=lambda i: (-pos[i], i))[:n]
            k["extend_by_rank"] = [1 if i in top else 0 for i in range(dp)]
            if "extend_ranks" in k:
                k["extend_ranks"] = n
    return out


def kind_decode_by_rank(spec_kind, nranks):
    """The decode requests a kind puts on each of nranks attention-DP ranks (rank i gets entry i): the spec's
    decode_requests_by_rank (busiest first: a lockstep round lasts as long as its busiest rank), else
    decode_requests_per_rank on every rank."""
    prof = spec_kind.get("decode_requests_by_rank")
    if prof:
        if len(prof) != nranks:
            raise SystemExit(f"kind {spec_kind['name']}: decode_requests_by_rank has {len(prof)} ranks, the layout "
                             f"{nranks} (step_proxy.py scale puts a spec on another layout)")
        return [int(round(x)) for x in prof]
    return [int(round(spec_kind["decode_requests_per_rank"]))] * nranks


def kind_extend_by_rank(spec_kind, nranks):
    """Which of nranks ranks carry a prompt chunk in the kind's rounds (rank i gets entry i, the order of
    decode_requests_by_rank): a mixed kind's extend_by_rank, else every rank of a mixed or prefill kind and none of a
    decode kind."""
    ext = spec_kind.get("extend_by_rank")
    if ext and spec_kind["type"] == "mixed":
        if len(ext) != nranks:
            raise SystemExit(f"kind {spec_kind['name']}: extend_by_rank has {len(ext)} ranks, the layout {nranks}")
        return [bool(x) for x in ext]
    return [spec_kind["type"] != "decode"] * nranks


def plan(spec, context_tol=0.10, min_rounds=200, min_hold_s=20.0, max_hold_s=90.0, establish_rounds=5,
         fill_tokens_per_s=None, stream_sample=True, stream_max_prompt=None, gate_interval=None, held_step_ms=None):
    """Groups of distinct decode requests per rank, the kinds' order and streams, the prompt tokens filled, and the
    run's time estimate (time_estimate). A kind's stream draws its requests' [prompt, cached] from the kind's
    prefill_request_sample when the spec has one and stream_sample is set (entries above stream_max_prompt dropped):
    each request is a prefix of its rank's stream base (one per rank, filled once, as long as the largest cached
    prefix drawn) and a distinct suffix; otherwise every request has the kind's median prompt and prefix-hit share.
    A mixed or prefill kind without a prompt length or prefix hit share is refused (check_prompts, PROMPT_RULE)."""
    check_prompts(spec)
    n = int(spec["layout"]["dp"])
    by = {k["name"]: kind_decode_by_rank(k, n) for k in spec["kinds"]}
    kinds = sorted(spec["kinds"], key=lambda k: -sum(by[k["name"]]))
    groups = []
    for k in kinds:
        d, ctx = by[k["name"]], int(round(k["decode_context_tokens"] or 0))
        if not any(d):
            g = next((g for g in groups if g["decode_requests_per_rank"] == 0), None)
            if g is None:
                g = {"decode_requests_per_rank": 0, "decode_requests_by_rank": [0] * n, "context_tokens": 0,
                     "kinds": []}
                groups.append(g)
        else:
            g = next((g for g in groups if g["decode_requests_per_rank"] and
                      abs(g["context_tokens"] - ctx) <= context_tol * ctx), None)
            if g is None:
                g = {"decode_requests_per_rank": 0, "decode_requests_by_rank": [0] * n, "context_tokens": ctx,
                     "kinds": []}
                groups.append(g)
            # a group holds, on each rank, as many distinct requests as its largest kind there
            g["decode_requests_by_rank"] = [max(a, b) for a, b in zip(g["decode_requests_by_rank"], d)]
            g["decode_requests_per_rank"] = max(g["decode_requests_by_rank"])
        g["kinds"].append(k["name"])
    for i, g in enumerate(groups):
        g["name"] = f"g{i}"
    streams = {}
    for k in spec["kinds"]:
        if k["type"] == "decode":
            continue
        p = int(round(k["prefill_prompt_tokens"]))
        prefix = int(round(k["prefill_prefix_hit_share"] * p))
        streams[k["name"]] = {"prompt_tokens": p, "prefix_tokens": prefix, "suffix_tokens": max(p - prefix, 1),
                              "chunk_prompt_tokens": k["prefill_tokens_per_step"]}
        smp = [[int(a), int(b)] for a, b in (k.get("prefill_request_sample") or [])
               if not stream_max_prompt or a <= stream_max_prompt] if stream_sample else []
        if smp:
            computed = sum(a - b for a, b in smp)
            streams[k["name"]].update(sample=smp, prefix_tokens=0, suffix_tokens=None,
                                      sample_prefix_hit_share=sum(b for _, b in smp) / sum(a for a, _ in smp),
                                      sample_computed_position_mean=sum((a - b) * (a + b) / 2 for a, b in smp)
                                      / computed if computed else None)
    by_name = {k["name"]: k for k in spec["kinds"]}
    order = []
    for g in groups:
        for name in g["kinds"]:
            k = by_name[name]
            order.append({"kind": name, "type": k["type"], "group": g["name"],
                          "decode_requests_per_rank": int(round(k["decode_requests_per_rank"])),
                          "decode_requests_by_rank": by[name],
                          "extend_by_rank": [int(x) for x in kind_extend_by_rank(k, n)],
                          "context_tokens": g["context_tokens"], "stream": streams.get(name)})
    # the sampled streams' shared base per rank: as long as the largest cached prefix any of them draws
    base = max((b for s in streams.values() for _, b in s.get("sample", [])), default=0)
    prefixes = sum(s["prefix_tokens"] for s in streams.values() if "sample" not in s) + base
    rank_fill = [sum(g["decode_requests_by_rank"][r] * g["context_tokens"] for g in groups) + prefixes
                 for r in range(n)]
    rank_req = [sum(g["decode_requests_by_rank"][r] for g in groups) + len([s for s in streams.values()
                                                                            if "sample" not in s]) + (1 if base else 0)
                for r in range(n)]
    out = {"context_tol": context_tol, "groups": groups, "order": order, "streams": streams,
           "stream_base_tokens": base,
           # the ranks prefill in lockstep: the busiest rank's fill bounds the fill phase
           "fill_prompt_tokens_per_rank": max(rank_fill), "fill_prompt_tokens_by_rank": rank_fill,
           "fill_prompt_tokens_total": sum(rank_fill),
           "fill_requests_per_rank": max(rank_req), "fill_requests_total": sum(rank_req)}
    out["time_estimate"] = time_estimate(spec, out, min_rounds, min_hold_s, max_hold_s, establish_rounds,
                                         fill_tokens_per_s, gate_interval, held_step_ms)
    return out


GATE_ESTIMATE_RULE = (
    "plan --prefill-gate --gate-interval N: the server's prefill-delay gate (--prefill-attempt-interval N with "
    "--prefill-single-round) lets ranks extend on one round in N + 1 and holds the N others decode-only, and drive "
    "--prefill-gate counts only the extending rounds of a mixed or prefill kind (gate_held), so each of its matched "
    "rounds comes with N held rounds: a cycle of the kind's median step plus N x the held round's step (--gate-held-step-ms, "
    "else gate_held_step: the median step of the spec's decode kind nearest the kind in decode requests a rank and "
    "decode context, relative distance summed; the kind's own step without one), its establish establish_rounds "
    "cycles and its hold min_rounds cycles, at least --min-hold-seconds and at most --max-hold-seconds. A decode kind "
    "is not gated. r2-main-base's main-1 opened the gate 249 times in 301.6 s (1.21 s a cycle) at DEP8 C=1024 gate "
    "16, where the spec's mix-d70-99 step is 560.75 ms and its nearest decode kind's 34.79 ms (1.117 s a cycle)"
)


def gate_held_step(spec, kind):
    """(ms, source) of a round the prefill-delay gate holds beside a mixed or prefill kind (GATE_ESTIMATE_RULE): the
    measured median step of the spec's decode kind nearest it in decode requests a rank and decode context (the sum of
    the two relative distances), or the kind's own median step when the spec has no decode kind with one."""
    def rel(a, b):
        a, b = float(a or 0), float(b or 0)
        return abs(a - b) / max(abs(b), 1.0)
    best = None
    for k in spec["kinds"]:
        ms = (k.get("measured_step_ms") or {}).get("median")
        if k["type"] != "decode" or ms is None:
            continue
        d = rel(k["decode_requests_per_rank"], kind["decode_requests_per_rank"]) + rel(
            k["decode_context_tokens"], kind["decode_context_tokens"])
        if best is None or d < best[0]:
            best = (d, ms, k["name"])
    if best is None:
        return (kind.get("measured_step_ms") or {}).get("median"), kind["name"]
    return best[1], best[2]


def time_estimate(spec, p, min_rounds=200, min_hold_s=20.0, max_hold_s=90.0, establish_rounds=5,
                  fill_tokens_per_s=None, gate_interval=None, held_step_ms=None):
    """Seconds the drive phases take, from the spec's measured median step per kind (every round matched): per kind
    establish (establish_rounds steps) and hold (min_rounds steps, at least min_hold_s, at most max_hold_s); the fill of
    the busiest rank's prompt tokens at fill_tokens_per_s a rank (default: the spec's prompt-only full-budget round,
    decode_rows_log_model budget_tokens / prompt_only_round_ms_median). Ramps, the token bank and routing are not
    estimated (DP4EP4 smokes: ramps 1.4-8.4 s a group, bank about 6.5 s, routing 2.5-4.2 s). gate_interval N (not
    None): a mixed or prefill kind's rounds are gated cycles (GATE_ESTIMATE_RULE), held rounds at held_step_ms (None:
    gate_held_step), its entry with "gate"; without it the estimate and its keys are as before."""
    by_name = {k["name"]: k for k in spec["kinds"]}
    kinds = {}
    for o in p["order"]:
        ms = (by_name[o["kind"]].get("measured_step_ms") or {}).get("median")
        if ms is None:
            kinds[o["kind"]] = None
            continue
        if gate_interval is not None and o["type"] != "decode":
            held, source = (held_step_ms, "--gate-held-step-ms") if held_step_ms is not None else gate_held_step(
                spec, by_name[o["kind"]])
            cycle = ms + gate_interval * held
            kinds[o["kind"]] = {"step_ms": ms, "establish_s": establish_rounds * cycle / 1e3,
                                "hold_s": min(max(min_rounds * cycle / 1e3, min_hold_s), max_hold_s),
                                "gate": {"interval": gate_interval, "rounds_per_matched_round": gate_interval + 1,
                                         "held_step_ms": held, "held_step_from": source, "cycle_ms": cycle,
                                         "matched_rounds_at_max_hold": int(max_hold_s * 1e3 // cycle)}}
            continue
        hold = min(max(min_rounds * ms / 1e3, min_hold_s), max_hold_s)
        kinds[o["kind"]] = {"step_ms": ms, "establish_s": establish_rounds * ms / 1e3, "hold_s": hold}
    model = spec.get("decode_rows_log_model") or {}
    if fill_tokens_per_s is None and model.get("prompt_only_round_ms_median") and model.get("budget_tokens"):
        fill_tokens_per_s = model["budget_tokens"] / model["prompt_only_round_ms_median"] * 1e3
    fill = p["fill_prompt_tokens_per_rank"] / fill_tokens_per_s if fill_tokens_per_s else None
    timed = [v for v in kinds.values() if v]
    kinds_s = sum(v["establish_s"] + v["hold_s"] for v in timed)
    out = {"min_rounds": min_rounds, "min_hold_s": min_hold_s, "max_hold_s": max_hold_s,
           "establish_rounds": establish_rounds, "kinds": kinds, "kinds_s": kinds_s,
           "kinds_without_step_ms": [k for k, v in kinds.items() if v is None],
           "fill_tokens_per_s_per_rank": fill_tokens_per_s, "fill_s": fill,
           "total_s": kinds_s + fill if fill is not None else None}
    if gate_interval is not None:
        out["prefill_gate"] = {"interval": gate_interval, "held_step_ms": held_step_ms, "rule": GATE_ESTIMATE_RULE}
    return out


# ------------------------------------------------------------------------------------------- composition rule

def kind_target(spec_kind, nranks=None, verify_rows=6, round_budget=None):
    """What a round of the kind holds on one rank: the spec's decode requests, prompt tokens and decode context. With
    nranks, per rank: its decode requests (kind_decode_by_rank) and, on a mixed round, the prompt tokens left in the
    round's token budget (prefill_tokens_per_step + verify_rows x decode_requests_per_rank, the spec's median rank's
    round) beside its verify rows. round_budget (drive --round-budget: the served configuration's chunk, when it differs
    from the spec's) replaces that budget, so a mixed round of a build serving another chunk matches with the prompt
    tokens its own budget leaves (prompt_tokens too, at the median rank). A mixed kind with extend_by_rank
    (kind_extend_by_rank) gives each rank its line (line_by_rank: Mix where it extends, Decode where it only decodes,
    with no prompt target) and the count of extending ranks a round must have (extend_ranks)."""
    by = kind_decode_by_rank(spec_kind, nranks) if nranks else None
    prompt_by = None
    budget = spec_kind["prefill_tokens_per_step"] + verify_rows * spec_kind["decode_requests_per_rank"]
    prompt = spec_kind["prefill_tokens_per_step"] if spec_kind["type"] != "decode" else 0
    if round_budget and spec_kind["type"] != "decode":
        budget = round_budget
        prompt = max(budget - verify_rows * spec_kind["decode_requests_per_rank"], 0) if spec_kind["type"] == "mixed" \
            else min(prompt, budget)
    ext = kind_extend_by_rank(spec_kind, nranks) if nranks and spec_kind.get("extend_by_rank") else None
    if by and spec_kind["type"] == "mixed":
        prompt_by = [max(budget - verify_rows * d, 0) if (ext is None or ext[i]) else 0 for i, d in enumerate(by)]
    out = {"line": LINE_KIND[spec_kind["type"]], "type": spec_kind["type"],
           "decode_rows": int(round(spec_kind["decode_requests_per_rank"])),
           "decode_rows_by_rank": by, "prompt_tokens_by_rank": prompt_by, "prompt_tokens": prompt,
           "round_budget": round_budget, "context_tokens": spec_kind["decode_context_tokens"] or 0}
    if ext is not None:
        out.update(line_by_rank=["Mix" if x else "Decode" for x in ext], extend_ranks=sum(ext))
    return out


def target_line(target, rank):
    """The line a rank writes in a round of the target: its line_by_rank entry, else the kind's line."""
    lb = target.get("line_by_rank")
    return lb[rank] if lb and 0 <= rank < len(lb) else target["line"]


def round_matches(row, target, nranks, tol=TOLERANCES):
    """(matched, reason) of one batch_log.round_rows row against a kind target (kind_target)."""
    if row["step_ms"] is None:
        return False, "no-next-line"
    line = target_line(target, row["rank"])
    if row["kind"] != line:
        return False, f"line-{row['kind']}"
    d = target["decode_rows"]
    by = target.get("decode_rows_by_rank")
    if by and 0 <= row["rank"] < len(by):
        d = by[row["rank"]]
    if abs(row["decode_rows"] - d) > max(tol["decode_rows_abs"], tol["decode_rows_rel"] * d):
        return False, "decode-rows"
    if target.get("line_by_rank"):
        # a mixed kind in which some ranks only decode: exactly extend_ranks ranks extend in the round
        extend = row["peer_kinds"].get("Mix", 0) + row["peer_kinds"].get("Prefill", 0) + (line == "Mix")
        if extend != target["extend_ranks"] or extend + row["peer_kinds"].get("Decode", 0) + (line == "Decode") < nranks:
            return False, "peers-not-lockstep"
        if line == "Decode":
            return True, "matched"
    if target["type"] != "decode":
        p = target["prompt_tokens"]
        pb = target.get("prompt_tokens_by_rank")
        if pb and 0 <= row["rank"] < len(pb):
            p = pb[row["rank"]]
        if row["prompt_tokens"] is None or abs(row["prompt_tokens"] - p) > tol["prompt_tokens_rel"] * p:
            return False, "prompt-tokens"
        if not target.get("line_by_rank") and row["peer_kinds"].get(target["line"], 0) < nranks - 1:
            return False, "peers-not-lockstep"
    else:
        ctx = target["context_tokens"]
        if ctx and row.get("avg_seq_len") is not None and abs(row["avg_seq_len"] - ctx) > tol["context_rel"] * ctx:
            return False, "context"
        if row["peer_kinds"].get("Prefill", 0) + row["peer_kinds"].get("Mix", 0) > 0:
            return False, "peer-extend"
    return True, "matched"


def gate_held(row, target):
    """Whether a round of a prompt-carrying kind (mixed, prefill) is one the prefill-delay gate held: no rank extends
    in it (the row's line is Decode and no peer wrote a Prefill or Mix line). TokenSpeed's gate
    (--prefill-attempt-interval N --prefill-any-attempt-interval N --prefill-single-round) admits prompts on one
    round in N + 1, so between two of a mixed kind's rounds every rank decodes N rounds; drive and measure
    --prefill-gate leave those out of the kind's rounds (kind_rounds) instead of failing it on them."""
    return (target["type"] != "decode" and row["kind"] == "Decode"
            and row["peer_kinds"].get("Prefill", 0) + row["peer_kinds"].get("Mix", 0) == 0)


def kind_rounds(rows, target, nranks, tol=TOLERANCES, prefill_gate=False):
    """Per rank, its timed rows (step_ms known) with whether each matches the target, [(row, ok, reason)] in time
    order; with prefill_gate the rounds the gate held (gate_held) are left out and counted. Returns (by_rank, held):
    the one view of a window drive's establish and hold and measure read."""
    by_rank, held = collections.defaultdict(list), 0
    for row in rows:
        if row["step_ms"] is None:
            continue
        if prefill_gate and gate_held(row, target):
            held += 1
            continue
        ok, why = round_matches(row, target, nranks, tol)
        by_rank[row["rank"]].append((row, ok, why))
    return by_rank, held


def is_established(by_rank, ranks, n):
    """Whether each rank's last n rounds (kind_rounds) all match: drive's establish rule."""
    return all(len(by_rank.get(r, [])) >= n and all(x[1] for x in by_rank[r][-n:]) for r in ranks)


def established_at(rows, target, ranks, n, tol=TOLERANCES, prefill_gate=False):
    """The UTC time of the first row after which the establish rule (is_established) holds over rows, the window's
    rows read in time order as drive reads them live; None when it never does (measure's replay of a window)."""
    nranks = len(ranks)
    last = {r: collections.deque(maxlen=n) for r in ranks}
    for row in rows:
        if row["step_ms"] is None or row["rank"] not in last or (prefill_gate and gate_held(row, target)):
            continue
        last[row["rank"]].append(round_matches(row, target, nranks, tol)[0])
        if all(len(v) == n and all(v) for v in last.values()):
            return row["utc"]
    return None


def stream_computed_tokens(stream):
    """The prompt tokens one of a stream's requests leaves to compute past its cached prefix (stream_text): the
    suffix, or over a prefill_request_sample the mean of each entry's (its prompt less a cached prefix of 64 tokens
    or more, at least 16)."""
    smp = stream.get("sample")
    if smp:
        return sum(max(p - c, 16) if c >= 64 else p for p, c in smp) / len(smp)
    return stream["suffix_tokens"]


def stream_inflight_by_rank(spec_kind, stream, nranks, verify_rows, chunk_tokens, round_budget=None):
    """drive --stream-inflight auto: per rank, the stream requests the kind keeps in flight, so that the prompt
    tokens queued when the rank admits are the kind's prompt target (kind_target). Under the prefill-delay gate a
    rank admits on one round in N + 1 and its whole queue is waiting then; without it, each round. With u a request's
    computed tokens (stream_computed_tokens) and P the rank's target: a rank whose target fills its round (P + u above
    the round's room, the chunk (round_budget, else chunk_tokens) less its verify rows) keeps ceil(P / u) + 1, so its
    round stays full beside the chunked remainder of the last one; any other keeps P / u rounded half up, at least 1,
    all of which the round takes. A rank that does not extend (kind_extend_by_rank) keeps none. The fixed 4 a rank
    queued 4 x 3,844 = 15,376 prompt tokens a round on main 2e9b2d76 at DEP8 C=1024 against the spec's 32,127
    (r2-proxy-fix)."""
    t = kind_target(spec_kind, nranks, verify_rows, round_budget)
    ext = kind_extend_by_rank(spec_kind, nranks)
    u = max(stream_computed_tokens(stream), 1.0)
    chunk = round_budget or chunk_tokens
    out = []
    for r in range(nranks):
        p = t["prompt_tokens_by_rank"][r] if t.get("prompt_tokens_by_rank") else t["prompt_tokens"]
        if not ext[r] or not p:
            out.append(0)
            continue
        room = chunk - verify_rows * (t["decode_rows_by_rank"][r] if t.get("decode_rows_by_rank") else 0)
        out.append(int(-(-p // u)) + 1 if p + u > room else max(1, int(p / u + 0.5)))
    return out


def stream_admission(spec, p, inflight, round_budget=None):
    """plan --stream-inflight N|auto: per prompt-carrying kind of plan p, what its stream queues on each rank when the
    rank admits: the requests in flight (inflight_by_rank: N on each extending rank, or auto's
    stream_inflight_by_rank), a request's computed tokens (stream_computed_tokens), the prompt tokens the round takes
    (queued_prompt_tokens_by_rank: in flight x computed, at most the round's room, the chunk less the rank's verify
    rows) and the kind's prompt target (prompt_tokens_by_rank, kind_target), each queued amount's share off it
    (off_target_by_rank) and whether it is within TOLERANCES' prompt_tokens_rel (within_tolerance_by_rank): the check,
    before a drive, that the stream can form the kind."""
    n, verify = int(spec["layout"]["dp"]), spec["verify_rows_per_request"]
    chunk = round_budget or spec["chunk_tokens"]
    by_name = {k["name"]: k for k in spec["kinds"]}
    out = {}
    for name, st in p["streams"].items():
        k = by_name[name]
        ext = kind_extend_by_rank(k, n)
        counts = (stream_inflight_by_rank(k, st, n, verify, chunk, round_budget) if inflight == "auto"
                  else [int(inflight) if x else 0 for x in ext])
        t = kind_target(k, n, verify, round_budget)
        u = stream_computed_tokens(st)
        targets = [t["prompt_tokens_by_rank"][r] if t.get("prompt_tokens_by_rank") else t["prompt_tokens"]
                   if ext[r] else 0 for r in range(n)]
        rows = t.get("decode_rows_by_rank") or [0] * n
        queued = [min(c * u, chunk - verify * d) for c, d in zip(counts, rows)]
        off = [q / x - 1.0 if x else None for q, x in zip(queued, targets)]
        out[name] = {"inflight": inflight, "inflight_by_rank": counts, "computed_tokens_per_request": u,
                     "queued_prompt_tokens_by_rank": queued, "prompt_tokens_by_rank": targets,
                     "off_target_by_rank": off,
                     "within_tolerance_by_rank": [x is None or abs(x) <= TOLERANCES["prompt_tokens_rel"] for x in off]}
    return out


def summary(values):
    if not values:
        return {"n": 0}
    return {"n": len(values), "p10": percentile(values, 0.1), "median": statistics.median(values),
            "p90": percentile(values, 0.9), "mean": statistics.fmean(values)}


def iso(t):
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------- measure

def measure_kind(rows, target, ranks, tol=TOLERANCES, prefill_gate=False, establish_rounds=None):
    """A kind's rounds in a window (kind_rounds): matched per rank, the reasons of the others, the matched rounds' step
    time and the composition achieved. prefill_gate: the rounds the gate held (gate_held) are not the kind's
    (gate_held_rounds counts them). establish_rounds: also established_utc, when the window's rows first met drive's
    establish rule (established_at), the replay of an establish phase."""
    nranks = len(ranks)
    per_rank = {r: {"rounds": 0, "matched": 0} for r in ranks}
    reasons = collections.Counter()
    steps, rank_steps = [], collections.defaultdict(list)
    comp = collections.defaultdict(list)
    rank_comp = collections.defaultdict(lambda: collections.defaultdict(list))
    by_rank, held = kind_rounds([row for row in rows if row["rank"] in per_rank], target, nranks, tol, prefill_gate)
    for row, ok, why in sorted((x for v in by_rank.values() for x in v), key=lambda x: x[0]["ts"]):
        per_rank[row["rank"]]["rounds"] += 1
        reasons[why] += 1
        line = target_line(target, row["rank"])
        if row["kind"] == line:
            comp["decode_rows"].append(row["decode_rows"])
            rank_comp[row["rank"]]["decode_rows"].append(row["decode_rows"])
            if line != "Decode" and row["prompt_tokens"] is not None:
                rank_comp[row["rank"]]["prompt_tokens"].append(row["prompt_tokens"])
            if line != "Decode":
                comp["prompt_tokens"].append(row["prompt_tokens"])
                if row.get("cached_token"):
                    comp["cached_tokens_first_chunk"].append(row["cached_token"])
            elif row.get("avg_seq_len") is not None:
                comp["context_tokens"].append(row["avg_seq_len"])
        if ok:
            per_rank[row["rank"]]["matched"] += 1
            steps.append(row["step_ms"])
            rank_steps[row["rank"]].append(row["step_ms"])
    total = sum(v["rounds"] for v in per_rank.values())
    matched = sum(v["matched"] for v in per_rank.values())
    return {"step_ms": summary(steps),
            "matched_rounds": matched, "rounds": total, "matched_fraction": matched / total if total else None,
            "per_rank": {str(r): {**v, "matched_fraction": v["matched"] / v["rounds"] if v["rounds"] else None,
                                  "step_ms_median": statistics.median(rank_steps[r]) if rank_steps[r] else None,
                                  **{f"{x}_median": statistics.median(rank_comp[r][x]) if rank_comp[r][x] else None
                                     for x in ("decode_rows", "prompt_tokens")}}
                         for r, v in per_rank.items()},
            "min_matched_rounds_per_rank": min((v["matched"] for v in per_rank.values()), default=0),
            "reasons": dict(reasons), "prefill_gate": bool(prefill_gate), "gate_held_rounds": held,
            **({"established_utc": established_at(rows, target, ranks, establish_rounds, tol, prefill_gate)}
               if establish_rounds else {}),
            "composition": {k: {"median": statistics.median(v), "p10": percentile(v, .1), "p90": percentile(v, .9)}
                            for k, v in comp.items() if v}}


def window_phases(spec, windows, round_budget=None, prefill_gate=False, establish_rounds=None):
    """A phases document for measure from explicit KIND=START,END log windows (ranks: the spec's layout), so the
    matching rounds of any stretch of a run, not only drive's kind windows, can be timed against a kind."""
    names = {k["name"] for k in spec["kinds"]}
    out = []
    for w in windows:
        kind, _, span = w.partition("=")
        start, _, end = span.partition(",")
        if kind not in names or not start or not end or parse_time(start) >= parse_time(end):
            raise SystemExit(f"--window {w!r}: expected KIND=START,END with a kind of the spec and START < END")
        out.append({"name": f"kind:{kind}", "type": "kind", "kind": kind, "start_utc": start, "end_utc": end})
    return {"schema": PHASES_SCHEMA, "ranks": list(range(int(spec["layout"]["dp"]))), "round_budget": round_budget,
            "prefill_gate": bool(prefill_gate), "establish_rounds": establish_rounds,
            "phases": out, "source": "measure --window"}


def lease_wait(record_dir):
    """Seconds from the lease request to the lock (board/leased-job.sh's record), with both times."""
    try:
        req = open(os.path.join(record_dir, "lock-requested-utc")).read().strip()
        times = dict(line.split(None, 1) for line in open(os.path.join(record_dir, "times.txt")) if " " in line)
        got = times["lock_acquired_utc"].strip()
    except (OSError, KeyError, ValueError):
        return None
    req_t = parse_time(req[:26] + "Z" if "." in req else req)
    return {"requested_utc": req, "acquired_utc": got, "seconds": parse_time(got) - req_t}


def server_load(run_json):
    """Seconds from manage_server.py run's start to its first client (the server's load to readiness)."""
    with open(run_json) as fh:
        run = json.load(fh)
    clients = run.get("clients") or []
    if not run.get("started_at") or not clients or not clients[0].get("started_at"):
        return None
    return {"started_utc": run["started_at"], "ready_utc": clients[0]["started_at"],
            "seconds": parse_time(clients[0]["started_at"]) - parse_time(run["started_at"])}


def measure(spec, log, phases, run_json=None, lease_record=None, tol=None, events=None, lag=batch_log.ROUND_LAG):
    tol = dict(TOLERANCES, **(tol or phases.get("tolerances") or {}))
    if events is None:
        events = batch_log.load_events([log])
    by_name = {k["name"]: k for k in spec["kinds"]}
    ranks = [int(r) for r in phases["ranks"]]
    verify = spec["verify_rows_per_request"]
    kinds = {}
    for ph in phases["phases"]:
        if ph.get("type") != "kind":
            continue
        k = by_name[ph["kind"]]
        start, end = parse_time(ph["start_utc"]), parse_time(ph["end_utc"])
        rows = batch_log.round_rows(events, start, end, verify, tol["peer_tol_ms"] / 1e3, lag)
        target = kind_target(k, len(ranks), verify, phases.get("round_budget"))
        res = measure_kind(rows, target, ranks, tol, phases.get("prefill_gate", False), phases.get("establish_rounds"))
        ramp = next((p for p in phases["phases"] if p["name"] == f"ramp:{ph.get('group')}"), {})
        kinds[k["name"]] = {"type": k["type"], "share_of_rank_time": k["share_of_rank_time"],
                            "window_utc": [ph["start_utc"], ph["end_utc"]], "seconds": end - start,
                            "target": target, "spec_measured_step_ms": k.get("measured_step_ms"),
                            "group_context_tokens": ph.get("group_context_tokens"),
                            "ramp_context_tokens_median": ramp.get("context_tokens_median"),
                            "stream": ph.get("stream"),
                            **{x: ph[x] for x in ("stream_requests_finished", "stream_prompt_tokens_median",
                                                  "stream_cached_share") if x in ph}, **res}
        sm = (k.get("measured_step_ms") or {}).get("median")
        kinds[k["name"]]["median_vs_spec"] = (res["step_ms"]["median"] / sm - 1.0
                                              if sm and res["step_ms"].get("median") else None)
    wall = collections.OrderedDict()
    if lease_record:
        lw = lease_wait(lease_record)
        if lw:
            wall["lease_wait"] = lw
    if run_json:
        ld = server_load(run_json)
        if ld:
            wall["load"] = ld
    for ph in phases["phases"]:
        wall[ph["name"]] = {"start_utc": ph["start_utc"], "end_utc": ph["end_utc"],
                            "seconds": parse_time(ph["end_utc"]) - parse_time(ph["start_utc"])}
    if phases["phases"]:
        wall["proxy_total"] = {"seconds": parse_time(phases["phases"][-1]["end_utc"]) -
                               parse_time(phases["phases"][0]["start_utc"])}
    return {"schema": RESULT_SCHEMA, "label": "screen: step-kind proxy (not a serving point)",
            "spec": {"configuration": spec["configuration"], "commit": spec["commit"], "layout": spec["layout"],
                     "scaled_from": spec.get("scaled_from"), "provisional": spec.get("provisional")},
            "log": os.path.abspath(log) if log else None, "ranks": ranks, "tolerances": tol, "round_lag": lag,
            "routing": phases.get("routing"), "kinds": kinds, "wall": wall,
            "fill": next((p for p in phases["phases"] if p["name"] == "fill"), None)}


# ------------------------------------------------------------------------------------------------ estimate

def estimate(spec, speedups, touches=None):
    """1 / (1 - sum_k share_k x (1 - 1 / s_k)) over the kinds touched (default: every kind in speedups)."""
    shares = {k["name"]: k["share_of_rank_time"] for k in spec["kinds"]}
    touched = list(touches) if touches else list(speedups)
    unknown = [k for k in touched if k not in shares]
    if unknown:
        raise SystemExit(f"kinds {unknown} are not in the spec ({sorted(shares)})")
    missing = [k for k in touched if k not in speedups]
    if missing:
        raise SystemExit(f"no speedup for touched kinds {missing}")
    terms = {k: shares[k] * (1.0 - 1.0 / speedups[k]) for k in touched}
    saved = sum(terms.values())
    if saved >= 1.0:
        raise SystemExit(f"saved share {saved} >= 1: no finite estimate")
    return {"throughput_ratio": 1.0 / (1.0 - saved), "saved_share": saved, "terms": terms,
            "speedups": {k: speedups[k] for k in touched}, "shares": {k: shares[k] for k in touched}}


SPEC_SIDE = "spec"


def run_steps(paths, stat="median", spec=None):
    """{kind: [the kind's step-time stat of each proxy run]} over proxy.json files; the path SPEC_SIDE ("spec")
    stands for the spec's own measured_step_ms (the full run the kinds were read from), so --before spec --after RUN
    weighs how far a proxy run's kinds land from the full run as one throughput ratio."""
    out = collections.defaultdict(list)
    for p in paths:
        if p == SPEC_SIDE:
            if spec is None:
                raise SystemExit("--before/--after spec needs the spec")
            for k in spec["kinds"]:
                v = (k.get("measured_step_ms") or {}).get(stat)
                if v is not None:
                    out[k["name"]].append(v)
            continue
        with open(p) as fh:
            res = json.load(fh)
        for name, k in res["kinds"].items():
            v = k["step_ms"].get(stat)
            if v is not None:
                out[name].append(v)
    return out


def merge_kinds(merge, before_ms, after_ms):
    """Each SMALL kind of merge ({small: parent}) takes its parent's step times on both sides (so s_small =
    s_parent): a kind the runs did not drive counts at its own share with its parent's speedup."""
    for small, parent in (merge or {}).items():
        if parent not in before_ms or parent not in after_ms:
            raise SystemExit(f"--merge {small}={parent}: {parent} is not in both sides' runs")
        before_ms[small], after_ms[small] = list(before_ms[parent]), list(after_ms[parent])


def estimate_from_runs(spec, before, after, touches=None, stat="median", merge=None):
    b, a = run_steps(before, stat, spec), run_steps(after, stat, spec)
    merge_kinds(merge, b, a)
    common = [k for k in b if k in a]
    touched = list(touches) if touches else common
    sp = {k: statistics.median(b[k]) / statistics.median(a[k]) for k in touched}
    res = estimate(spec, sp, touched)
    res["merged"] = dict(merge or {})
    res["runs"] = {"before": list(before), "after": list(after), "stat": stat,
                   "before_ms": {k: b[k] for k in touched}, "after_ms": {k: a[k] for k in touched}}
    if any(len(b[k]) > 1 or len(a[k]) > 1 for k in touched):
        lo = estimate(spec, {k: min(b[k]) / max(a[k]) for k in touched}, touched)["throughput_ratio"]
        hi = estimate(spec, {k: max(b[k]) / min(a[k]) for k in touched}, touched)["throughput_ratio"]
        res["range"] = [lo, hi]
    return res


# ------------------------------------------------------------------------------------------------- driving

def agentx_pool(tokenizer_dir, seed=0):
    """AgentX's prompt content: the token pool of AIPerf's coding corpus (agentx-harness, the client InferenceX's
    AgentX scenario installs; its semianalysis_cc_traces_weka loaders register default_prompt_corpus coding), built
    by aiperf's CodingContentGenerator with the checkpoint's tokenizer after aiperf's RNG is seeded with seed.
    Returns (token ids, the tokenizer's block-separation token id, the agentx-harness version)."""
    import importlib.metadata
    from aiperf.common import random_generator as rng
    from aiperf.common.tokenizer import Tokenizer
    from aiperf.config.dataset.content import PromptConfig
    from aiperf.dataset.generator.coding_content import CodingContentGenerator
    rng.reset()
    rng.init(seed)
    tok = Tokenizer.from_pretrained(tokenizer_dir, trust_remote_code=True)
    gen = CodingContentGenerator(config=PromptConfig(), tokenizer=tok)
    try:
        version = importlib.metadata.version("agentx-harness")
    except importlib.metadata.PackageNotFoundError:
        version = None
    return list(gen._tool_pool), tok.block_separation_token_id, version


def compose_blocks(pool, sep, key, n, block):
    """n tokens as AIPerf composes a trace prompt from hash blocks (aiperf sample_tokens_from_corpus with the
    block-separation token): per block of `block` tokens, sep (when not None) and then the pool's tokens from an
    offset the hash of key and the block index picks, wrapping at the pool's end."""
    out, i, size = [], 0, len(pool)
    while len(out) < n:
        b = min(block, n - len(out))
        if sep is not None:
            out.append(sep)
            b -= 1
        off = int(hashlib.sha256(f"{key}#{i}".encode()).hexdigest()[:12], 16) % size
        while b > 0:
            take = pool[off:off + b]
            out += take
            b -= len(take)
            off = 0
        i += 1
    return out


class Bank:
    """Token bank and the prompt text of a key (a bracketed key line + bank tokens decoded to text): kind source,
    a contiguous slice of a text corpus; kind agentx, AgentX's coding-corpus blocks (agentx_pool, compose_blocks)."""

    def __init__(self, tokenizer_dir, corpus, max_bytes, kind="source", seed=0, block_tokens=64, pool_fn=None):
        import tokenizers
        path = tokenizer_dir if tokenizer_dir.endswith(".json") else os.path.join(tokenizer_dir, "tokenizer.json")
        self.tok = tokenizers.Tokenizer.from_file(path)
        self.kind, self.block, self.sep, self.version = kind, None, None, None
        if kind == "agentx":
            self.ids, self.sep, self.version = (pool_fn or agentx_pool)(os.path.dirname(path), seed)
            self.block, self.files, self.seed = block_tokens, 0, seed
            return
        files = []
        for c in corpus or []:
            if os.path.isdir(c):
                files += sorted(p for p in glob.glob(os.path.join(c, "**", "*"), recursive=True)
                                if p.endswith((".md", ".py", ".rs", ".txt")) and os.path.isfile(p))
            else:
                files.append(c)
        text, used = [], 0
        for p in files:
            with open(p, errors="replace") as fh:
                s = fh.read()
            text.append(s)
            used += len(s.encode())
            if used >= max_bytes:
                break
        self.text = "".join(text)
        self.ids = self.tok.encode(self.text, add_special_tokens=False).ids
        self.files = len(text)

    def describe(self):
        d = {"bank": self.kind, "files": self.files, "bank_tokens": len(self.ids)}
        if self.kind == "agentx":
            d.update(bank_seed=self.seed, block_tokens=self.block, block_separation_token=self.sep,
                     agentx_harness=self.version)
        return d

    def prompt(self, key, n_tokens):
        n = max(n_tokens - 8, 1)
        if self.block:
            # the separation token is special: keep it in the text (AIPerf decodes with skip_special_tokens=False)
            return f"[{key}]\n" + self.tok.decode(compose_blocks(self.ids, self.sep, key, n, self.block),
                                                   skip_special_tokens=False)
        h = int(hashlib.sha256(key.encode()).hexdigest()[:12], 16)
        off = h % len(self.ids)
        ids = (self.ids[off:off + n] if off + n <= len(self.ids)
               else self.ids[off:] + (self.ids * (1 + n // len(self.ids)))[:n - (len(self.ids) - off)])
        return f"[{key}]\n" + self.tok.decode(ids)


class Server:
    def __init__(self, base_url, model, timeout=3600.0):
        u = urllib.parse.urlparse(base_url)
        self.host, self.port, self.model, self.timeout = u.hostname, u.port or 80, model, timeout

    def conn(self):
        return http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)

    def complete(self, prompt, cid, max_tokens=1):
        """A non-streamed completion; returns (status, usage or error text, seconds)."""
        body = json.dumps({"model": self.model, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0,
                           "ignore_eos": True})
        t0 = time.time()
        c = self.conn()
        try:
            c.request("POST", "/v1/completions", body, {"Content-Type": "application/json", "X-Correlation-ID": cid})
            r = c.getresponse()
            data = r.read()
        finally:
            c.close()
        if r.status != 200:
            return r.status, data[:500].decode(errors="replace"), time.time() - t0
        return 200, json.loads(data).get("usage") or {}, time.time() - t0

    def base_url(self):
        return f"http://{self.host}:{self.port}"

    def control(self, path, payload=None):
        """POST a control call (e.g. /start_profile, /stop_profile); returns (status, body text)."""
        return server_profile.control(self.base_url(), path, payload, self.timeout)


class Holder(threading.Thread):
    """One decoding request held open: streamed, ignore_eos; cancel() closes the stream (the server aborts it)."""

    def __init__(self, server, prompt_fn, cid, max_tokens):
        super().__init__(daemon=True)
        self.server, self.prompt_fn, self.cid, self.max_tokens = server, prompt_fn, cid, max_tokens
        self.stop, self.conn = threading.Event(), None
        self.status, self.chunks, self.error, self.done, self.first_chunk = None, 0, None, False, None

    def run(self):
        try:
            body = json.dumps({"model": self.server.model, "prompt": self.prompt_fn(), "max_tokens": self.max_tokens,
                               "temperature": 0, "ignore_eos": True, "stream": True})
            self.conn = self.server.conn()
            self.conn.request("POST", "/v1/completions", body,
                              {"Content-Type": "application/json", "X-Correlation-ID": self.cid})
            r = self.conn.getresponse()
            self.status = r.status
            if r.status != 200:
                self.error = r.read()[:500].decode(errors="replace")
                return
            while not self.stop.is_set():
                line = r.fp.readline()
                if not line:
                    break
                if line.startswith(b"data:"):
                    if b"[DONE]" in line:
                        self.done = True
                        break
                    self.chunks += 1
                    if self.first_chunk is None:
                        self.first_chunk = time.time()
        except Exception as exc:  # noqa: BLE001 (a cancelled stream ends in a socket error)
            if not self.stop.is_set():
                self.error = repr(exc)
        finally:
            if self.conn is not None:
                self.conn.close()

    def cancel(self):
        self.stop.set()
        try:
            if self.conn is not None and self.conn.sock is not None:
                self.conn.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass


class Follower(threading.Thread):
    """Batch events appended to the server log, parsed as they come (batch_log.LogTail, parse_line); touches the
    lease's grace file (GPU_LEASE_GRACE_FILE) every 30 s while it runs."""

    def __init__(self, log):
        super().__init__(daemon=True)
        self.tail, self.events, self.lock, self.stop, self.seen = batch_log.LogTail(log), [], threading.Lock(), \
            threading.Event(), 0
        self.grace = os.environ.get("GPU_LEASE_GRACE_FILE")
        self.last_touch = 0.0

    def run(self):
        while not self.stop.is_set():
            self.poll()
            time.sleep(0.2)

    def poll(self):
        lines = self.tail.poll()
        new = lines[self.seen:]
        self.seen = len(lines)
        evs = [e for e in (batch_log.parse_line(x) for x in new)
               if e and e["kind"] in ("Prefill", "Mix", "Decode") and e["ts"]]
        with self.lock:
            self.events.extend(evs)
        if self.grace and time.time() - self.last_touch > 30:
            try:
                os.utime(self.grace, None)
            except OSError:
                pass
            self.last_touch = time.time()

    def since(self, t0):
        with self.lock:
            return [e for e in self.events if e["ts"] >= t0]


class Driver:
    def __init__(self, a, spec):
        self.a, self.spec = a, spec
        self.plan = plan(spec, a.context_tol, a.min_rounds, a.min_hold_seconds, a.max_hold_seconds,
                         a.establish_rounds, stream_sample=not a.stream_median, stream_max_prompt=a.stream_max_prompt)
        self.tol = dict(TOLERANCES, peer_tol_ms=a.peer_tol_ms)
        self.server = Server(a.base_url, a.model)
        self.nranks = int(spec["layout"]["dp"])
        self.phases, self.routing = [], None
        self.nonce = a.nonce or dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S")
        self.out = a.out
        os.makedirs(self.out, exist_ok=True)
        self.prefix_cache = {}
        self.stream_count = collections.Counter()
        self.stream_lock = threading.Lock()
        self.stream_usage = collections.defaultdict(list)
        self.errors = []

    def note(self, msg):
        print(f"[step_proxy {iso(time.time())}] {msg}", flush=True)

    def phase(self, name, start, **extra):
        p = {"name": name, "start_utc": iso(start), "end_utc": iso(time.time()), **extra}
        self.phases.append(p)
        self.save()
        self.note(f"phase {name}: {time.time() - start:.1f} s")
        return p

    def save(self):
        doc = {"schema": PHASES_SCHEMA, "spec_file": os.path.abspath(self.a.spec),
               "spec_sha256": sha256_file(self.a.spec), "ranks": list(range(self.nranks)), "nonce": self.nonce,
               "plan": self.plan, "tolerances": self.tol, "round_budget": self.a.round_budget,
               "prefill_gate": self.a.prefill_gate, "establish_rounds": self.a.establish_rounds,
               "stream_inflight": self.a.stream_inflight,
               "routing": self.routing, "phases": self.phases,
               "errors": self.errors[:50], "argv": sys.argv}
        tmp = os.path.join(self.out, "phases.json.tmp")
        with open(tmp, "w") as fh:
            json.dump(doc, fh, indent=1)
        os.replace(tmp, os.path.join(self.out, "phases.json"))

    # -- route
    def route(self, fol):
        t0 = time.time()
        ids, probes = {}, []
        for i in range(self.a.max_probes):
            cid = f"step-proxy-{self.nonce}-{i}"
            fol.poll()
            mark = time.time()
            status, usage, secs = self.server.complete(f"Probe {cid}: say one word.", cid, 1)
            time.sleep(0.5)
            fol.poll()
            ranks = sorted({e["dp_rank"] for e in fol.since(mark - 0.05) if e["kind"] in ("Prefill", "Mix")})
            probes.append({"cid": cid, "status": status, "ranks": ranks})
            if status == 200 and len(ranks) == 1 and ranks[0] not in ids:
                ids[ranks[0]] = cid
            if len(ids) == self.nranks:
                break
        self.routing = {"mechanism": "X-Correlation-ID header; SMG --policy consistent_hashing --routing-key-headers "
                                     "x-correlation-id keeps one ID on one attention-DP rank",
                        "ids": {str(r): c for r, c in sorted(ids.items())}, "probes": len(probes),
                        "probe_log": probes}
        self.phase("route", t0, type="setup")
        if len(ids) != self.nranks:
            raise SystemExit(f"routing: found IDs for ranks {sorted(ids)} of {self.nranks} in {len(probes)} probes")
        return ids

    # -- prompts
    def decode_key(self, g, r, j):
        return f"{self.nonce} {g} rank{r} request{j}"

    def prefix_text(self, kind, r):
        key = (kind, r)
        if key not in self.prefix_cache:
            s = self.plan["streams"][kind]
            self.prefix_cache[key] = self.bank.prompt(f"{self.nonce} {kind} rank{r} prefix", s["prefix_tokens"])
        return self.prefix_cache[key]

    def base_text(self, r, n_tokens):
        """The first n_tokens of rank r's stream base (one bank key per rank: every length is a prefix of the
        longest, so a drawn request's cached prefix hits the filled base's pages)."""
        return self.bank.prompt(f"{self.nonce} stream rank{r} base", n_tokens)

    def stream_text(self, kind, r, n):
        s = self.plan["streams"][kind]
        if s.get("sample"):
            # rank r's n-th request draws sample entry r + n x ranks (the ranks walk the sample interleaved)
            p, c = s["sample"][(r + n * self.nranks) % len(s["sample"])]
            suffix = self.bank.prompt(f"{self.nonce} {kind} rank{r} turn{n}", max(p - c, 16) if c >= 64 else p)
            return self.base_text(r, c) + "\n" + suffix if c >= 64 else suffix
        return self.prefix_text(kind, r) + "\n" + self.bank.prompt(f"{self.nonce} {kind} rank{r} turn{n}",
                                                                    s["suffix_tokens"])

    # -- fill
    def fill(self, ids):
        t0 = time.time()
        tasks = []
        for g in self.plan["groups"]:
            for j in range(g["decode_requests_per_rank"]):
                for r in range(self.nranks):
                    if j >= g["decode_requests_by_rank"][r]:
                        continue
                    tasks.append((r, lambda g=g, r=r, j=j: self.bank.prompt(self.decode_key(g["name"], r, j),
                                                                           g["context_tokens"])))
        for kind, s in self.plan["streams"].items():
            if "sample" in s:
                continue
            for r in range(self.nranks):
                tasks.append((r, lambda kind=kind, r=r: self.prefix_text(kind, r)))
        if self.plan.get("stream_base_tokens"):
            for r in range(self.nranks):
                tasks.append((r, lambda r=r: self.base_text(r, self.plan["stream_base_tokens"])))
        usage, failures = [], []

        def one(task):
            r, fn = task
            status, u, secs = self.server.complete(fn(), ids[r], 1)
            return r, status, u, secs
        with concurrent.futures.ThreadPoolExecutor(self.a.fill_parallel * self.nranks) as ex:
            for r, status, u, secs in ex.map(one, tasks):
                if status == 200:
                    usage.append(u)
                else:
                    failures.append({"rank": r, "status": status, "error": u})
        prompt = [u.get("prompt_tokens") for u in usage if u.get("prompt_tokens") is not None]
        cached = [((u.get("prompt_tokens_details") or {}).get("cached_tokens")) for u in usage]
        p = self.phase("fill", t0, type="setup", requests=len(tasks), failed=len(failures),
                       failures=failures[:10], prompt_tokens_total=sum(prompt),
                       prompt_tokens_per_rank=sum(prompt) / self.nranks if prompt else None,
                       prompt_tokens_median=statistics.median(prompt) if prompt else None,
                       cached_tokens_total=sum(c for c in cached if c is not None)
                       if any(c is not None for c in cached) else None)
        if failures:
            raise SystemExit(f"fill: {len(failures)} of {len(tasks)} requests failed: {failures[:3]}")
        return p

    # -- live composition
    def wait_kind(self, fol, target, t_from, until_fn, timeout):
        """Poll the log until until_fn(rows_by_rank) holds; returns rows_by_rank or None at timeout."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            fol.poll()
            rows = batch_log.round_rows(fol.since(t_from), t_from, time.time() + 10,
                                        self.spec["verify_rows_per_request"], self.tol["peer_tol_ms"] / 1e3,
                                        batch_log.ROUND_LAG)
            rounds, _ = kind_rounds(rows, target, self.nranks, self.tol, self.a.prefill_gate)
            by_rank = {r: [(row, ok) for row, ok, _ in v] for r, v in rounds.items()}
            if until_fn(by_rank):
                return by_rank
            time.sleep(1.0)
        return None

    def last_reasons(self, fol, target, t_from, n=10):
        """Per rank, why its last n rounds since t_from did or did not match (the record of a kind that did not form)."""
        rows = batch_log.round_rows(fol.since(t_from), t_from, time.time() + 10,
                                    self.spec["verify_rows_per_request"], self.tol["peer_tol_ms"] / 1e3,
                                    batch_log.ROUND_LAG)
        out = collections.defaultdict(list)
        for row in rows:
            why = "gate-held" if self.a.prefill_gate and gate_held(row, target) else \
                round_matches(row, target, self.nranks, self.tol)[1]
            out[str(row["rank"])].append(
                [row["kind"], row["decode_rows"], row["prompt_tokens"], row.get("avg_seq_len"), why])
        return {r: v[-n:] for r, v in out.items()}

    def established(self, by_rank):
        return is_established(by_rank, range(self.nranks), self.a.establish_rounds)

    # -- streams
    def stream_inflight(self, k, ext):
        """The requests in flight per rank of kind k's stream: --stream-inflight N on each extending rank, or with
        auto stream_inflight_by_rank."""
        if self.a.stream_inflight == "auto":
            return stream_inflight_by_rank(k, self.plan["streams"][k["name"]], self.nranks,
                                           self.spec["verify_rows_per_request"], self.spec["chunk_tokens"],
                                           self.a.round_budget)
        return [int(self.a.stream_inflight) if x else 0 for x in ext]

    def start_stream(self, kind, ids, inflight):
        """Feed the kind's stream: inflight[r] requests in flight on rank r."""
        stop = threading.Event()
        threads = []

        def feed(r):
            while not stop.is_set():
                with self.stream_lock:
                    n = self.stream_count[(kind, r)]
                    self.stream_count[(kind, r)] += 1
                try:
                    status, u, secs = self.server.complete(self.stream_text(kind, r, n), ids[r], 1)
                except Exception as exc:  # noqa: BLE001
                    status, u = None, repr(exc)
                if status == 200:
                    self.stream_usage[kind].append(u)
                else:
                    self.errors.append({"stream": kind, "rank": r, "status": status, "error": str(u)[:300]})
                    time.sleep(1.0)
        for r in range(self.nranks):
            for _ in range(inflight[r]):
                t = threading.Thread(target=feed, args=(r,), daemon=True)
                t.start()
                threads.append(t)
        return stop, threads

    def stop_stream(self, stream, timeout=120.0):
        """Stop a kind's stream and wait for its requests in flight, so none lands in the next kind's window."""
        stream[1].set()
        deadline = time.time() + timeout
        for t in stream[2]:
            t.join(max(deadline - time.time(), 0.0))

    def run(self):
        a = self.a
        fol = Follower(a.log)
        fol.start()
        t0 = time.time()
        self.bank = Bank(a.tokenizer, a.corpus, a.corpus_max_bytes, a.bank, a.bank_seed, a.bank_block_tokens)
        self.phase("bank", t0, type="setup", **self.bank.describe())
        ids = self.route(fol)
        if a.no_fill:
            self.phase("fill", time.time(), type="setup", skipped=True, requests=0, failed=0, prompt_tokens_total=0)
        else:
            self.fill(ids)
        by_name = {k["name"]: k for k in self.spec["kinds"]}
        stream = None
        profiling = self.start_profile()
        try:
            for g in self.plan["groups"]:
                holders = {r: [] for r in range(self.nranks)}
                self.holders = holders
                t0 = time.time()
                n, nr = g["decode_requests_per_rank"], g["decode_requests_by_rank"]

                def hold(g, r):
                    # the rank's next distinct request of the group (its prompt was filled; a cancelled one's
                    # index is taken again, a prefix-cache hit)
                    j = len(holders[r])
                    h = Holder(self.server, lambda g=g, r=r, j=j: self.bank.prompt(
                        self.decode_key(g["name"], r, j), g["context_tokens"]), ids[r], a.max_tokens)
                    h.start()
                    holders[r].append(h)
                for j in range(n):
                    for r in range(self.nranks):
                        if j < nr[r]:
                            hold(g, r)
                ramp_ctx = None
                if n:
                    target = {"line": "Decode", "type": "decode", "decode_rows": n, "decode_rows_by_rank": nr,
                              "prompt_tokens": 0, "context_tokens": 0}
                    got = self.wait_kind(fol, target, t0, self.established, a.ramp_timeout)
                    if got is None:
                        self.phase(f"ramp:{g['name']}", t0, type="setup", group=g["name"], established=False,
                                   last_rounds=self.last_reasons(fol, target, t0))
                        raise SystemExit(f"ramp {g['name']}: ranks did not reach {nr} decoding requests in "
                                         f"{a.ramp_timeout} s")
                    ctx = [row["avg_seq_len"] for r in got for row, ok in got[r][-a.establish_rounds:] if ok]
                    ramp_ctx = statistics.median(ctx) if ctx else None
                self.phase(f"ramp:{g['name']}", t0, type="setup", group=g["name"], decode_requests_per_rank=n,
                           decode_requests_by_rank=nr, context_tokens_median=ramp_ctx,
                           holder_errors=[h.error for hs in holders.values() for h in hs if h.error][:5])
                for name in g["kinds"]:
                    k = by_name[name]
                    d = int(round(k["decode_requests_per_rank"]))
                    dr = kind_decode_by_rank(k, self.nranks)
                    t0 = time.time()
                    for r in range(self.nranks):
                        while len(holders[r]) > dr[r]:
                            holders[r].pop().cancel()
                        while len(holders[r]) < dr[r]:
                            hold(g, r)
                    if stream is not None and stream[0] != name:
                        self.stop_stream(stream)
                        stream = None
                    ext = kind_extend_by_rank(k, self.nranks)
                    inflight = None
                    if name in self.plan["streams"]:
                        inflight = self.stream_inflight(k, ext)
                        stop, threads = self.start_stream(name, ids, inflight)
                        stream = (name, stop, threads)
                    target = kind_target(k, self.nranks, self.spec["verify_rows_per_request"], a.round_budget)
                    got = self.wait_kind(fol, target, t0, self.established, a.establish_timeout)
                    if got is None:
                        self.phase(f"establish:{name}", t0, type="setup", established=False,
                                   stream_inflight_by_rank=inflight, last_rounds=self.last_reasons(fol, target, t0))
                        self.errors.append({"kind": name, "error": "not established"})
                        self.note(f"kind {name} did not form within {a.establish_timeout} s; skipped")
                        continue
                    self.phase(f"establish:{name}", t0, type="setup", established=True)
                    t1 = time.time()

                    def held(by_rank, t1=t1):
                        el = time.time() - t1
                        if el >= a.max_hold_seconds:
                            return True
                        return el >= a.min_hold_seconds and all(
                            sum(ok for _, ok in by_rank.get(r, [])) >= a.min_rounds for r in range(self.nranks))
                    self.wait_kind(fol, target, t1, held, a.max_hold_seconds + 30)
                    s = self.plan["streams"].get(name)
                    self.phase(f"kind:{name}", t1, type="kind", kind=name, group=g["name"],
                               decode_requests_per_rank=d, decode_requests_by_rank=dr,
                               extend_by_rank=[int(x) for x in ext], group_context_tokens=g["context_tokens"],
                               stream=dict(s, inflight_per_rank=a.stream_inflight, inflight_by_rank=inflight)
                               if s else None,
                               holder_errors=[h.error for hs in holders.values() for h in hs if h.error][:5])
                if stream is not None:
                    self.stop_stream(stream)
                    stream = None
                for hs in holders.values():
                    for h in hs:
                        h.cancel()
        finally:
            if stream is not None:
                stream[1].set()
            # on every exit, a failed ramp or kind included, cancel the held decode requests: a request left open
            # when the process exits can stay queued in the server and decode on (ignore_eos, max_tokens) into the
            # next client's windows
            for hs in (getattr(self, "holders", None) or {}).values():
                for h in hs:
                    h.cancel()
            if profiling:
                self.stop_profile()
            fol.stop.set()
        self.stream_summary()
        self.save()

    def start_profile(self):
        """--profile-activities: POST /start_profile {"activities": [...], "output_dir": --profile-dir} once the fill
        is done, so the profile frames the ramps and the held kinds (the full run's composition), not the fill's
        prefill-only prompts; e.g. EXPERT_LOAD, whose stop writes one *.expert-load.pt a rank. True when started."""
        a = self.a
        if not a.profile_activities:
            return False
        t0 = time.time()
        rec = server_profile.start(self.server.base_url(), a.profile_activities, a.profile_dir, self.server.timeout)
        self.phase("profile:start", t0, type="setup", activities=rec["activities"], output_dir=rec["output_dir"],
                   status=rec["status"], response=rec["response"])
        if not rec["ok"]:
            raise SystemExit(f"/start_profile {rec['activities']}: HTTP {rec['status']}: {rec['response']}")
        return True

    def stop_profile(self):
        """POST /stop_profile (on every exit once started) and list what the profile wrote; a server that cannot be
        reached is an error of the run, not an exception that would hide the one the drive is exiting on."""
        t0 = time.time()
        rec = server_profile.stop(self.server.base_url(), self.a.profile_dir, self.server.timeout)
        if not rec["ok"]:
            self.errors.append({"profile": "stop", "status": rec["status"], "error": rec["response"][:300]})
        self.phase("profile:stop", t0, type="setup", status=rec["status"], response=rec["response"],
                   files=rec["files"])

    def stream_summary(self):
        for kind, us in self.stream_usage.items():
            p = [u.get("prompt_tokens") for u in us if u.get("prompt_tokens")]
            c = [(u.get("prompt_tokens_details") or {}).get("cached_tokens") for u in us]
            c = [x for x in c if x is not None]
            for ph in self.phases:
                if ph.get("kind") == kind:
                    ph["stream_requests_finished"] = len(us)
                    ph["stream_prompt_tokens_median"] = statistics.median(p) if p else None
                    ph["stream_cached_share"] = (sum(c) / sum(p)) if c and p else None


def inflight_arg(text):
    """--stream-inflight: a count of at least 1, or auto."""
    if text == "auto":
        return text
    try:
        n = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a count or auto, got {text!r}") from None
    if n < 1:
        raise argparse.ArgumentTypeError(f"expected at least 1, got {n}")
    return n


def state_log():
    path = os.environ.get("MANAGE_SERVER_STATE_FILE")
    if not path:
        return None
    with open(path) as fh:
        return json.load(fh).get("stderr_log")


# ------------------------------------------------------------------------------------------------- CLI

def render_result(res):
    lines = ["| kind | type | share | window s | matched / rounds | min matched a rank | step ms p10 | median | p90 "
             "| mean | spec median | vs spec | decode rows | decode rows by rank | prompt tokens | context |",
             "|" + "---|" * 16]
    for name, k in res["kinds"].items():
        s, c = k["step_ms"], k["composition"]
        f = lambda v, d=1: "-" if v is None else f"{v:.{d}f}"  # noqa: E731
        lines.append(
            f"| {name} | {k['type']} | {k['share_of_rank_time']:.3f} | {k['seconds']:.1f} | {k['matched_rounds']} / "
            f"{k['rounds']} ({f(k['matched_fraction'], 3)}) | {k['min_matched_rounds_per_rank']} | {f(s.get('p10'))} | "
            f"{f(s.get('median'))} | {f(s.get('p90'))} | {f(s.get('mean'))} | "
            f"{f((k.get('spec_measured_step_ms') or {}).get('median'))} | "
            f"{'-' if k.get('median_vs_spec') is None else format(100 * k['median_vs_spec'], '+.1f') + ' %'} | "
            f"{f(c.get('decode_rows', {}).get('median'), 0)} | "
            f"{', '.join(f(v.get('decode_rows_median'), 0) for _, v in sorted(k['per_rank'].items(), key=lambda x: int(x[0])))} | "
            f"{f(c.get('prompt_tokens', {}).get('median'), 0)} | "
            f"{f(c.get('context_tokens', {}).get('median'), 0)} |")
    lines.append("")
    lines.append("| phase | seconds |")
    lines.append("|---|---|")
    for name, w in res["wall"].items():
        lines.append(f"| {name} | {w['seconds']:.1f} |")
    return "\n".join(lines)


# The route phase stops at the first probe that gives the last rank its ID; this bounds only a failure. Starts of the
# reference configuration needed 14 to 43 probes, and pr5-b's found 7 ranks of 8 in 64 and lost a 697 s start, its
# rerun 8 in 28 (dsv41-mi355-dep8-rebuild-on-main r2c-screens-s2): 64 sat inside that spread.
ROUTE_MAX_PROBES = 256


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    sc = sub.add_parser("scale")
    sc.add_argument("spec")
    sc.add_argument("--dp", type=int, required=True)
    sc.add_argument("--ep", type=int, required=True)
    sc.add_argument("--gpus", type=int, required=True)
    sc.add_argument("--out", required=True)
    sc.add_argument("--uniform", action="store_true",
                    help="every rank at the kind's decode_requests_per_rank (no busiest-first profile): for a build "
                         "that spreads requests evenly over its ranks instead of pinning them")
    sc.add_argument("--kinds", metavar="NAME,NAME", help="keep only these kinds")
    pl = sub.add_parser("plan")
    pl.add_argument("spec")
    pl.add_argument("--context-tol", type=float, default=0.10)
    pl.add_argument("--min-rounds", type=int, default=200)
    pl.add_argument("--min-hold-seconds", type=float, default=20.0)
    pl.add_argument("--max-hold-seconds", type=float, default=90.0)
    pl.add_argument("--establish-rounds", type=int, default=5)
    pl.add_argument("--stream-median", action="store_true")
    pl.add_argument("--stream-max-prompt", type=int)
    pl.add_argument("--stream-inflight", type=inflight_arg, metavar="N|auto",
                    help="add stream_admission: per prompt-carrying kind and rank, the prompt tokens drive's stream "
                         "with this --stream-inflight queues against the kind's target")
    pl.add_argument("--round-budget", type=int, help="with --stream-inflight: drive's --round-budget")
    pl.add_argument("--fill-tokens-per-s", type=float,
                    help="prompt tokens a rank prefills per second in the fill (default: the spec's prompt-only "
                         "full-budget round, decode_rows_log_model)")
    pl.add_argument("--prefill-gate", action="store_true",
                    help="as drive's --prefill-gate: the server runs the prefill-delay gate, so a mixed or prefill "
                         "kind's establish and hold count one round in N + 1 (GATE_ESTIMATE_RULE); needs --gate-interval")
    pl.add_argument("--gate-interval", type=int, metavar="N",
                    help="with --prefill-gate: the server's --prefill-attempt-interval N (16 at DEP8 C=1024)")
    pl.add_argument("--gate-held-step-ms", type=float, metavar="MS",
                    help="with --prefill-gate: the step of a round the gate holds (default: gate_held_step, the spec's "
                         "nearest decode kind's median step)")
    dr = sub.add_parser("drive")
    dr.add_argument("--spec", required=True)
    dr.add_argument("--out", required=True, help="directory for phases.json and proxy.json")
    dr.add_argument("--base-url", default=os.environ.get("SERVER_BASE_URL"))
    dr.add_argument("--log", help="server log with the batch lines (default: MANAGE_SERVER_STATE_FILE's stderr_log)")
    dr.add_argument("--model", default="deepseek-ai/DeepSeek-V4.1-Flash", help="served model name")
    dr.add_argument("--tokenizer", required=True, help="checkpoint directory (tokenizer.json) or the file")
    dr.add_argument("--bank", choices=("source", "agentx"), default="source",
                    help="prompt token bank: source, the --corpus files; agentx, AgentX's coding-corpus blocks")
    dr.add_argument("--corpus", action="append", help="text file or directory (repeatable; --bank source)")
    dr.add_argument("--corpus-max-bytes", type=int, default=16_000_000)
    dr.add_argument("--bank-seed", type=int, default=0, help="aiperf's RNG seed for the agentx pool")
    dr.add_argument("--bank-block-tokens", type=int, default=64,
                    help="tokens a block of an agentx prompt (AIPerf's weka default_block_size)")
    dr.add_argument("--context-tol", type=float, default=0.10)
    dr.add_argument("--peer-tol-ms", type=float, default=TOLERANCES["peer_tol_ms"])
    dr.add_argument("--max-probes", type=int, default=ROUTE_MAX_PROBES,
                    help=f"route phase: probe requests sent until every rank has an ID (default {ROUTE_MAX_PROBES})")
    dr.add_argument("--fill-parallel", type=int, default=4, help="fill requests in flight per rank")
    dr.add_argument("--max-tokens", type=int, default=65536, help="max_tokens of a held decode request")
    dr.add_argument("--stream-inflight", type=inflight_arg, default=4, metavar="N|auto",
                    help="stream requests in flight per extending rank (2 let a rank's queue run dry every ~29 Mix "
                         "rounds on DP4EP4: the attention-DP prefill gate then held 10 decode-only rounds); auto: per "
                         "kind and rank, as many as make the queue the kind's prompt target (stream_inflight_by_rank; "
                         "4 queued 15,376 prompt tokens against the DEP8 C=1024 spec's 32,127)")
    dr.add_argument("--prefill-gate", action="store_true",
                    help="the server runs TokenSpeed's prefill-delay gate (--prefill-attempt-interval N, with "
                         "--prefill-single-round): it admits prompts on one round in N + 1, so a mixed or prefill "
                         "kind's establish, hold and measure count only the rounds in which a rank extends and skip "
                         "the ones the gate holds (gate_held); a kind's hold then reaches --min-rounds N + 1 times "
                         "slower, so --max-hold-seconds bounds it"),
    dr.add_argument("--no-fill", action="store_true",
                    help="skip the fill: for a build whose prefix cache does not keep the filled prompts (the ramp "
                         "then prefills every decode prompt itself; give a --ramp-timeout long enough for it)")
    dr.add_argument("--kinds", metavar="NAME,NAME",
                    help="drive only these kinds of the spec (its other kinds are neither filled nor held), e.g. one "
                         "kind held long under a kernel trace")
    dr.add_argument("--stream-median", action="store_true",
                    help="every stream request at the kind's median prompt and prefix-hit share, even when the spec "
                         "has a prefill_request_sample (default: draw from the sample)")
    dr.add_argument("--stream-max-prompt", type=int,
                    help="drop sample entries whose prompt exceeds this many tokens")
    dr.add_argument("--round-budget", type=int,
                    help="tokens a round of the served configuration holds (its chunk), when it differs from the "
                         "spec's: a mixed rank's prompt target is this less its verify rows (default the spec's)")
    dr.add_argument("--establish-rounds", type=int, default=5)
    dr.add_argument("--establish-timeout", type=float, default=300.0)
    dr.add_argument("--ramp-timeout", type=float, default=900.0)
    dr.add_argument("--min-rounds", type=int, default=200)
    dr.add_argument("--min-hold-seconds", type=float, default=20.0)
    dr.add_argument("--max-hold-seconds", type=float, default=90.0)
    dr.add_argument("--nonce", help="prompt key prefix (default: the start time)")
    dr.add_argument("--profile-activities", metavar="A,B",
                    help="POST /start_profile with these activities after the fill and /stop_profile after the last "
                         "kind (on every exit), e.g. EXPERT_LOAD (a server started with "
                         "--expert-distribution-recorder-mode stat; one *.expert-load.pt a rank)")
    dr.add_argument("--profile-dir", help="with --profile-activities: the profile's output_dir")
    me = sub.add_parser("measure")
    me.add_argument("--spec", required=True)
    me.add_argument("--log", required=True)
    me.add_argument("--phases", help="drive's phases.json (or --window)")
    me.add_argument("--window", action="append", default=[], metavar="KIND=START,END",
                    help="instead of --phases: time KIND's matching rounds in this log window (ISO 8601 UTC), e.g. a "
                         "ramp or any stretch of a run not driven by drive; repeatable")
    me.add_argument("--round-budget", type=int, help="with --window: the served chunk (drive --round-budget)")
    me.add_argument("--prefill-gate", action="store_true",
                    help="with --window: the server ran the prefill-delay gate (drive --prefill-gate); with --phases "
                         "the drive's own setting is read")
    me.add_argument("--establish-rounds", type=int,
                    help="with --window: also give established_utc, when each rank's last N rounds first all matched "
                         "(drive's establish rule replayed over the window)")
    me.add_argument("--run-json")
    me.add_argument("--lease-record")
    me.add_argument("--lag", type=int, default=batch_log.ROUND_LAG, choices=(0, 1),
                    help="round time convention (batch_log.dp_rounds): 1 (default, ROUND_LAG) the gap after the next "
                         "round's dispatch; 0 the gap after the round's own lines (results written before it)")
    me.add_argument("--out")
    es = sub.add_parser("estimate")
    es.add_argument("--spec", required=True)
    es.add_argument("--before", action="append", default=[])
    es.add_argument("--after", action="append", default=[])
    es.add_argument("--speedup", action="append", default=[], metavar="KIND=S")
    es.add_argument("--touches", action="append", default=[], metavar="KIND")
    es.add_argument("--merge", action="append", default=[], metavar="SMALL=PARENT",
                    help="kind SMALL (not driven) takes PARENT's speedup at its own share (repeatable)")
    es.add_argument("--stat", default="median", choices=("median", "mean", "p10", "p90"))
    es.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    if a.mode == "scale":
        spec = load_spec(a.spec)
        out = scale_spec(spec, a.dp, a.ep, a.gpus, {"file": os.path.basename(a.spec), "sha256": sha256_file(a.spec)},
                         a.uniform, [x for x in (a.kinds or "").split(",") if x] or None)
        with open(a.out, "w") as fh:
            json.dump(out, fh, indent=1)
            fh.write("\n")
        return 0
    if a.mode == "plan":
        if a.prefill_gate != (a.gate_interval is not None):
            ap.error("plan: --prefill-gate and --gate-interval N go together")
        if a.gate_interval is not None and a.gate_interval < 0:
            ap.error("plan: --gate-interval N needs N >= 0")
        if a.gate_held_step_ms is not None and (not a.prefill_gate or a.gate_held_step_ms <= 0):
            ap.error("plan: --gate-held-step-ms needs --prefill-gate and a positive value")
        spec = load_spec(a.spec)
        p = plan(spec, a.context_tol, a.min_rounds, a.min_hold_seconds, a.max_hold_seconds, a.establish_rounds,
                 a.fill_tokens_per_s, not a.stream_median, a.stream_max_prompt, a.gate_interval, a.gate_held_step_ms)
        if a.stream_inflight is not None:
            p["stream_admission"] = stream_admission(spec, p, a.stream_inflight, a.round_budget)
        print(json.dumps(p, indent=1))
        return 0
    if a.mode == "drive":
        spec = load_spec(a.spec)
        a.log = a.log or state_log()
        if not a.base_url or not a.log:
            ap.error("drive needs --base-url and --log (or SERVER_BASE_URL and MANAGE_SERVER_STATE_FILE)")
        if a.bank == "source" and not a.corpus:
            ap.error("drive --bank source needs --corpus")
        if bool(a.profile_activities) != bool(a.profile_dir):
            ap.error("drive --profile-activities and --profile-dir go together")
        if a.kinds:
            want = [x for x in a.kinds.split(",") if x]
            unknown = sorted(set(want) - {k["name"] for k in spec["kinds"]})
            if unknown:
                ap.error(f"--kinds: {unknown} not in the spec")
            spec = dict(spec, kinds=[k for k in spec["kinds"] if k["name"] in want])
        d = Driver(a, spec)
        d.run()
        with open(os.path.join(a.out, "phases.json")) as fh:
            phases = json.load(fh)
        res = measure(spec, a.log, phases)
        with open(os.path.join(a.out, "proxy.json"), "w") as fh:
            json.dump(res, fh, indent=1)
        print(render_result(res))
        return 0 if res["kinds"] and not d.errors else 1
    if a.mode == "measure":
        spec = load_spec(a.spec)
        if bool(a.phases) == bool(a.window):
            ap.error("measure needs --phases or --window, not both")
        if a.window:
            phases = window_phases(spec, a.window, a.round_budget, a.prefill_gate, a.establish_rounds)
        else:
            with open(a.phases) as fh:
                phases = json.load(fh)
        res = measure(spec, a.log, phases, a.run_json, a.lease_record, lag=a.lag)
        if a.out:
            with open(a.out, "w") as fh:
                json.dump(res, fh, indent=1)
        print(render_result(res))
        return 0
    if a.mode == "estimate":
        spec = load_spec(a.spec)
        if a.speedup:
            sp = {}
            for x in a.speedup:
                k, _, v = x.partition("=")
                sp[k] = float(v)
            for x in a.merge:
                k, _, v = x.partition("=")
                if v not in sp:
                    ap.error(f"--merge {x}: no --speedup for {v}")
                sp[k] = sp[v]
            res = estimate(spec, sp, a.touches or None)
        elif a.before and a.after:
            res = estimate_from_runs(spec, a.before, a.after, a.touches or None, a.stat,
                                     dict(x.partition("=")[::2] for x in a.merge))
        else:
            ap.error("estimate needs --speedup KIND=S, or --before and --after proxy runs")
        if a.json:
            print(json.dumps(res, indent=1))
        else:
            for k in res["terms"]:
                print(f"{k}: share {res['shares'][k]:.4f} x (1 - 1/{res['speedups'][k]:.4f}) = {res['terms'][k]:.5f}")
            rng = f" (range {res['range'][0]:.4f} - {res['range'][1]:.4f})" if "range" in res else ""
            print(f"estimated full-run throughput change: x{res['throughput_ratio']:.4f}{rng}")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
