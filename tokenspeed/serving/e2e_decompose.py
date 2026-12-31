#!/usr/bin/env python3
"""Decompose one serving run (e.g. an evalscope perf run of R requests of L/O tokens at concurrency C)
from a TokenSpeed server log slice into per-DP-rank prefill / decode / idle time. --engine sglang|vllm|atom reads a
reference engine's records instead (engine_logs.py: SGLang's batch lines through the same rules, vLLM's Prometheus
parts, ATOM's engine-status lines and atom: histograms; --server-metrics adds the engine's Prometheus parts;
--parts-table says per part how each engine gives it).

Works for DP>1 logs (#dp-rank) and TP single-rank logs (no #dp-rank -> rank 0),
reads avg_accept_len when present (speculative configs).

Line semantics (tokenspeed-engine/crates/ts-control/src/batch_log.rs):
  * a line is emitted when a round is DISPATCHED (log_dispatch), so a line's
    timestamp is the start of its round;
  * every round with extends logs "Prefill batch." (all extends) or "Mix batch.";
  * a decode round logs "Decode batch." only when the per-rank round counter
    (which counts ALL rounds) is a multiple of --decode-log-interval
    (server_args.py default 40); its "gen throughput" = tokens committed by
    decode rounds since the previous Decode line / wall time since that line.

Attribution rule (per rank, consecutive lines a -> b of that rank, gap = b.ts - a.ts):
  * a = Prefill/Mix and b = Prefill/Mix: whole gap is prefill (one chunk round) when every round is logged
    (--decode-log-interval 1, or not given: then a warning says the prefill time is an upper bound). With
    --decode-log-interval N > 1 decode rounds between two Prefill/Mix lines are not logged, so prefill gets
    min(gap, c_med(chunk size)) and the excess is not prefill: it is hidden decode (decode_time_s, and
    prefill_gap_excess.hidden_decode_s) where the log proves a decode round ran in the gap (a Finish line in
    it, on a single-rank log with --window-from-aiperf: a request ends only after a decode round commits
    its last token), else unattributed (unattributed_s, neither prefill, decode nor idle); a warning is
    printed. c_med comes from these same gaps (median, robust while most gaps are back-to-back chunks);
    with N > 1 batch_log.py interval-fit also runs over the same window (one fit for all ranks), and when it is
    valid (batch_log.INTERVAL_FIT_VALID: at least 2 attention-DP ranks, >= 20 kept Decode-line intervals and at most
    20% dropped, R^2 >= 0.95, every rank's kept intervals covering >= 80% of the window, physical coefficients),
    every gap inside a rank's kept intervals takes the fit's split instead: prefill_time_s and decode_time_s
    become the line rule's outside them plus the fit's own prefill and decode, peer_wait_s (new: this rank's decode
    rounds lasting a peer's prefill chunk) is the fit's, unattributed_s is the line rule's outside them, idle is
    unchanged and interval_fit_residual_s (signed) is the covered time the fit leaves unexplained; per rank
    interval_fit keeps the line rule's figures (line_rule, line_rule_covered) beside the fit's, and the run's
    interval_fit the fit (coefficients, R^2, valid, invalid_reasons). An invalid fit (e.g. one replica) changes
    nothing and is named in a warning;
  * a = Prefill/Mix and b = Decode or end: prefill gets min(gap, c_med) where c_med
    is the rank's median Prefill->Prefill gap for that chunk size, the rest is
    decode (unlogged decode rounds follow the chunk);
  * a = Decode, b = Decode: whole gap is decode (any prefill round would have logged a line);
  * a = Decode, b = Prefill/Mix: decode gets min(gap, median Decode->Decode gap of the
    rank) (at most one log interval of unlogged decode rounds), the rest is
    'idle_between_waves' (rank empty, waiting for the client's next requests);
  * rank tail after its last line: decode until the rank's estimated end
    = last line + remaining decode tokens / last gen throughput, capped at run end;
    remaining tokens = rank decode tokens - tokens accounted by Decode lines.
  * idle = run span - prefill - decode - unattributed (start lag + end lag), before a valid interval fit
    moves covered time to peer_wait_s and interval_fit_residual_s (idle keeps its value).
  * with a given window (--window-from-aiperf) on a single-rank log (Finish lines carry no DP rank),
    a gap a -> b holding at least as many Finish lines as line a's running requests ends them all at
    the last of them (lf): prefill gets min(lf - a, c_med) when a is Prefill/Mix, decode the rest of
    [a, lf], and (lf, b] is 'idle_between_waves'; c_med then comes only from Prefill->Prefill gaps
    without a Finish line (chunks of one request). Such gaps are counted per rank in finish_split_gaps
    (n; from_prefill, those starting at a Prefill/Mix line, e.g. a turn shorter than one Decode-line
    interval; and the prefill, decode and idle seconds they were given).
The busiest rank of a run, in every table, model and fit below, is the rank with the largest prefill + decode
time (busiest_rank).
Per rank it also reports residency (max running requests, max queued requests on Decode lines,
i.e. waiting while the rank decodes) and the gap between
consecutive Decode lines at the rank's full batch with no prefill between them (one log interval
of decode rounds; --decode-log-interval converts it to a per-round time).

prefill_to_decode_gap_s (per rank): every Prefill/Mix line followed by a Decode line of the same rank is
a boundary between a prefill and the decode rounds after it (the first Decode line can come up to one
--decode-log-interval of rounds after the chunk). Per rank it gives n (boundaries), median and max
gap (s), the max gap's two line timestamps (max_prefill_line_utc, max_decode_line_utc) and stalls:
every boundary whose gap exceeds max(2 x (c_med(chunk) + Decode-line interval median), 1 s), with its
gap_s, prefill_line_utc and decode_line_utc. A long one is a request stalled between its last prefill
chunk and its first decode round (e.g. the first decode after a 50,000-token prefill). With
--benchmark-json each (phase, concurrency) slice gets its own record; a boundary whose two lines fall
in different slices is in neither; a gap split at Finish lines (finish_split_gaps above) ends requests and
waits for arrivals, so it is not a boundary. The per-rank stdout line prints it as p2d=n/median/max s, stalls N.

--window START,END (per --log, in place of --window-from-aiperf): decompose (and --step-table) only [START, END],
times as batch_log.parse_time reads them (ISO 8601, UTC when they carry no offset, or epoch seconds), e.g. a probe's
cut window or a window a trace or a tool printed; the run records it as window_given. It follows the same window
rules as --window-from-aiperf.

--step-compare A=JSON --step-compare B=JSON (instead of a decomposition): two one-run decompositions of this tool
with --step-table (e.g. traced against control, or one TokenSpeed build against another at the same load) bin by
bin (step_compare): per round kind and bin, the median round ms of A and B with their counts and B / A where both
have at least --step-compare-min-n (default 20) rounds: "decode" the clean decode-only rounds (clean_steps, bin
bsN/CONTEXT, gap / interval), "mix" the Mix -> Mix rounds (mix_rounds, bin dN/CONTEXT; upper bounds above
--decode-log-interval 1), "mix-full-budget" the full-budget Mix rounds (one bin per budget). Bins are per DP rank,
or with --step-compare-pool-ranks pooled over ranks (the n-weighted median of the ranks' bin medians, as the gap
table's matched batch). Per kind: matched bins, their summed rounds, the median ratio and its p10 / p90, and the
bins with too few rounds or on one side only.

--predict-intvty (with --step-table): the median and P90 interactivity of an AgentX run predicted from the step
table and the achieved acceptance over the requests of the AIPerf export (--intvty-export, default the
--window-from-aiperf file), with a batch-2 term for overlapping requests; see predict_intvty.

--step-kinds (instead of a decomposition; per --log a window, every round logged): the window as a few kinds of
attention-DP round (prefill / mixed / decode, binned by decode requests, padded graph batch and context) with their
share of rank time, step ms, per-rank shapes (--step-kinds-shapes: per class weighted by time, STEP_SHAPES_RULE),
prefilled requests (--step-kinds-spans), lockstep, stability over thirds,
a mixed kind's decode-row share (log model; with --step-kinds-trace a kernel trace's part model) and, with
--step-kinds-spec, the step-proxy-spec/1 JSON a step proxy reads; see step_kinds and step_kinds_spec.

--samples SAMPLES_JSONL (repeatable; amd-tracking apps/shared/gpu_admission.py samples, e.g. the load window's
and the measurement window's) adds gpu_activity to every stall record: the per-GPU activity, state and timeline
of profiling/gpu_activity.py for three windows, before_prefill (--samples-window s before the last Prefill/Mix
line), stall (from --samples-margin s after that line to --samples-margin s plus one Decode-line interval before
the first Decode line) and after_decode (--samples-window s from the first Decode line), and stall_timeline from
before_prefill to after_decode. One stdout line per stall window is printed. A window the log shows without a
Decode line (e.g. after a 1-output request's last Prefill line) is profiling/gpu_activity.py --window's job.

With --benchmark-json (amd-tracking run_evalscope_matrix.py output) the whole server log is
cut into one slice per phase first, from the phases' recorded start and finish times; a phase with
one result per concurrency (a matrix ladder) is cut per point and labelled PHASE-cC (slice PHASE-cC.log).

--predict models a closed-loop benchmark of R requests of L prompt and O output tokens at
concurrency C (R/C waves) from the fixed-batch measurements, and swaps measured terms between
configurations (what-ifs). Inputs are this tool's JSON of the measured runs (--runs CFG=JSON),
prefill ladders (--prefill NAME=BENCHMARK_JSON: an amd-tracking run_evalscope_matrix.py
--prefill-summary benchmark.json; its prompt_tokens must be L and its prefill_summary row of
concurrency C gives prefill_tok_per_s median) and decode times per output token (--tpot
NAME=CFG:MS, a number, or NAME=CFG:CSV@POINT, the decode_tpot_ms_median of row POINT of the
table written by amd-tracking report_retained_kv.py RUN --repetitions-only CSV):
  prediction(NAME)   = R*L / prefill tok/s(CFG) + waves*(O-1)*MS
Per configuration the medians over its runs of the busiest rank's prefill P, decode D, idle I and
the Decode-line step are taken; core = waves*(O-1)*step/acceptance (acceptance = RequestStats mean,
1 without speculation) and tail = D - core (ramp and drain). Every what-if keeps the terms it does
not swap:
  X as measured                      P_X + D_X + I_X
  X with Y's end-to-end prefill      P_Y + D_X + I_X        (and decode: P_X + D_Y + I_X)
  X with prefill table T's rate      R*L / tok/s(T) + D_X + I_X
  X, decode at NAME                  P_X + waves*(O-1)*MS + tail_X + I_X
  X, acceptance A                    P_X + waves*(O-1)/A*step_X + tail_X + I_X   (--acceptance X=A)

Error: per prefill->decode boundary at most |actual chunk - c_med| (chunk times
are tight, see chunk_time stats); the tail estimate is bounded by
decode_log_interval rounds. Mixed batches (if any) are counted as prefill time. With --decode-log-interval N > 1
a Prefill->Prefill gap's excess over c_med is not prefill (hidden decode or unattributed_s, above), so the prefill
time is then a lower bound up to |actual chunk - c_med| per gap, and prefill + unattributed_s its upper bound.

--chunk-model what-ifs prefill chunk sizes and placements from a two-parameter chunk-time line
t(x) = a + b x (x tokens in the chunk). --chunk-fit NAME=JSON[,JSON...] fits the line through the medians,
per chunk size, of the busiest rank's per-size median chunk time over this tool's measured runs (labels
measured or measured-N), least squares when more than two sizes (runs of one size give no line but
can still be a DECODE source); --chunk-line NAME=A_MS:B_US states a line
instead (an assumption, e.g. a bound). A fitted line also reports its fixed share a / t(x) at the largest
fitted size x (fixed_share, fixed_share_at: how much of a full chunk's time does not scale with its tokens)
and its spread over repetitions (spread): per size one median per repetition index N (the runs of every
input file at N together; label measured is N = 1); the line through every combination of one value per
size (combinations) gives a, b and the fixed share as [min, max] (a_ms_range, b_us_per_token_range,
fixed_share_range), beside each size's per-repetition values (per_repetition_points_ms, points_ms_range).
The line table prints the points with their [min, max], the a and b ranges and the fixed share with its
range. a, b, points and scenarios are those of the medians as before. --chunk-scenario
NAME=LINE:CHUNK:GROUPS[:DECODE] puts C prompts of
--prompt-tokens L round-robin on GROUPS independent prefill groups (1 = one TP group; 4 = four DP ranks),
each group packing its prompts first come first served into CHUNK-token chunks (a prompt's tail shares a
chunk with the next prompt's head, as TokenSpeed's chunked prefill does). Per --concurrency C it reports
  prefill_end_s = chunks of the busiest group x t(CHUNK) (the last partial chunk at t(remainder));
  ttft_own_mean_s = mean over prompts of the end of the chunk holding the prompt's last token;
and, with DECODE (a --chunk-fit NAME whose runs give, per concurrency, the busiest rank's full-batch
Decode-line gap / --decode-log-interval and its line-mean acceptance),
  decode_s = (--output-tokens - 1) / acceptance x step;  tok_per_s = C x O / (prefill_end_s + decode_s),
the throughput of one wave whose first tokens wait for the whole wave's prefill. Ratios are printed
against the first scenario.

--point-table JSON... --decode-log-interval N tabulates this tool's JSON (a decomposition), one row per run with ranks:
the busiest rank (largest prefill + decode time), its prefill chunks x median chunk ms; the full-batch decode round
(per rank the median full-batch Decode-line gap / N; over the ranks that have one, the upper median, element n // 2
of the sorted values); and the largest prefill_to_decode_gap_s max over ranks with its rank (Markdown, --out-json).

--accept-split REF=BENCHMARK_JSON --accept-split X=BENCHMARK_JSON ... (amd-tracking matrix benchmark.json files of
the same workload) splits each configuration's mean end-to-end latency gap to the first (REF), per point (phase
and concurrency) paired with REF's point of the same phase and concurrency (the same prompts and repetition), into
  ttft_part_ms   = TTFT_X - TTFT_REF                    (EvalScope "Avg TTFT (ms)")
  decode_part_ms = D x (TPOT_X - TPOT_REF)              (EvalScope "Avg TPOT (ms)", D = O - 1, O "Avg Output Tokens")
(a pair whose output lengths differ has no parts), and with --accept-decompose LABEL=JSON (this tool's
decomposition of that run: --benchmark-json --server-log --out-json) for every label and --decode-log-interval
N the decode part into DSpark acceptance and speed (below).
Per point and label: output tok/s, mean TTFT and TPOT (EvalScope summary), the decode step s (the full-batch
decode round of --point-table: per rank median full-batch Decode-line gap / N, upper median over ranks) and
the acceptance A from per-request values: --accept-requests LABEL=JSONL (amd-tracking evalscope_degeneracy.py
--requests output: per request EvalScope's (completion tokens - 1) / (stream chunks - 1)) and, matched by
request id (the stream's completion id is the server's rid), --accept-server-log LABEL=LOG (the server's
acc_len of each request's Finish line, `Req: RID Finish! Accept_num_tokens_avg: X` or RequestStats, read by
batch_log.acceptance_by_rid). The server's values are used when
every request of the point matched one (the server counts verify steps; EvalScope counts stream chunks, which
can carry more than one step), else EvalScope's per-request values; acceptance_source names the one used and
the largest per-request difference between the two is reported. A request of A_i tokens per step decodes in
(O-1) / A_i steps, so the mean TPOT is s x mean(1/A_i) and A is the harmonic mean 1 / mean(1/A_i); the
arithmetic means are shown for information, and so is EvalScope's summary "Avg Decoded Tok/Iter"
(acceptance_evalscope_summary), which counts output tokens per stream chunk, not acceptance: a chunk can carry
several steps (21-133 against a server acceptance of 5.12-5.38 with DSpark 5 in round 14's r14-perf-ep4). The decode
part splits into
  step_part_ms   = D x (s_X - s_REF) / A_REF          (X's step at REF's acceptance)
  accept_part_ms = D x s_X x (1/A_X - 1/A_REF)        (X's acceptance at X's step)
  other_part_ms  = D x [(TPOT_X - s_X/A_X) - (TPOT_REF - s_REF/A_REF)]  (decode time per token that is not
                   step / acceptance: prefill rounds interleaved at C >= 2, scheduling gaps)
which sum to decode_part_ms, and with ttft_part_ms to the latency gap, exactly; shares are parts / gap. The
two points of a pair must take A from the same source; a pair whose sources differ, or a point without
per-request acceptance, has no step, acceptance or other part (split_incomplete names why).
In log terms the decode rate is A / s, so log(rate_X / rate_REF) = log(A_X / A_REF) - log(s_X / s_REF)
(log_accept, log_step). Per label and concurrency the measured points (phase measured, measured-N) give
median [min, max] of every part, share and ratio over the per-repetition differences (n counts the repetitions
that have the part); warmup points
are listed in the per-point table only. --concurrency-list restricts the concurrencies (e.g. 1,2).
point_summary (and the last Markdown table) gives per label and concurrency the median [min, max] over the
measured points of tok/s, TTFT, TPOT, the acceptance used (with its source), EvalScope's summary acceptance
beside it, the decode step and step/A.
"""
import argparse, bisect, collections, csv, datetime as dt, hashlib, itertools, json, math, os, statistics, sys
from dataclasses import dataclass

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "profiling"))
from batch_log import acceptance_by_rid, aiperf_window, interval_fit, parse_lines, parse_ts, percentile  # noqa: E402
from gpu_activity import (load_samples, own_kfd_pids, parse_iso, window_activity, window_state,  # noqa: E402
                          window_timeline)


def fmt(value, spec):
    """value formatted with spec, '-' when it is None (a prefill-only run has no decode rate)."""
    return "-" if value is None else format(value, spec)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def busiest_rank(ranks):
    """(rank id, record) of the busiest rank of a run's "ranks": the largest prefill + decode time. Every table,
    model and fit of this tool takes this one rank."""
    k = max(ranks, key=lambda q: ranks[q]["prefill_time_s"] + ranks[q]["decode_time_s"])
    return k, ranks[k]


def prefill_to_decode_gaps(p2d, cmed, dmed):
    """Gaps between a rank's last Prefill/Mix line and its next Decode line: count, median, the
    largest with both line timestamps, and the ones longer than expected (a chunk + one Decode-line
    interval, times 2, and at least 1 s) as stalls."""
    if not p2d:
        return {"n": 0, "median": None, "max": None, "max_prefill_line_utc": None,
                "max_decode_line_utc": None, "stalls": []}
    iso = lambda t: dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    g, a, b = max(p2d, key=lambda x: x[0])
    stalls = [{"gap_s": x, "prefill_line_utc": iso(pa["ts"]), "decode_line_utc": iso(pb["ts"])}
              for x, pa, pb in p2d if x > max(2 * (cmed(pa.get("new_token", 0)) + (dmed or 0)), 1.0)]
    return {"n": len(p2d), "median": statistics.median(x for x, _, _ in p2d), "max": g,
            "max_prefill_line_utc": iso(a["ts"]), "max_decode_line_utc": iso(b["ts"]), "stalls": stalls}


def attach_samples(runs, samples, window_s=2.0, margin_s=1.0):
    """Add gpu_activity to every prefill_to_decode_gap_s stall record: the window before the stall (prefill:
    window_s before the last Prefill/Mix line), the stall itself (from margin_s after that line to the
    first Decode line minus margin_s plus one Decode-line interval, since that line is logged after up to
    --decode-log-interval decode rounds) and after it (decode: window_s from the first Decode line)."""
    own = own_kfd_pids(samples)
    for r in runs:
        for x in r["ranks"].values():
            dli = x.get("decode_line_interval_median_s") or 0.0
            for st in x["prefill_to_decode_gap_s"]["stalls"]:
                a, b = parse_iso(st["prefill_line_utc"]), parse_iso(st["decode_line_utc"])
                stall_end = max(a + margin_s, b - margin_s - dli)
                acts = {"before_prefill": window_activity(samples, a - window_s, a, own),
                        "stall": window_activity(samples, a + margin_s, stall_end, own),
                        "after_decode": window_activity(samples, b, b + window_s, own)}
                st["gpu_activity"] = {k: {**v, **window_state(v)} for k, v in acts.items()}
                st["gpu_activity"]["own_kfd_pids"] = sorted(own)
                st["gpu_activity"]["stall_timeline"] = window_timeline(samples, a - window_s, b + window_s, own)
    return runs


def stall_activity_lines(runs):
    """One stdout line per stall and window: state and per GPU busy share / own cu_occupancy mean / SDMA share."""
    out = []
    for r in runs:
        for k, x in r["ranks"].items():
            for st in x["prefill_to_decode_gap_s"]["stalls"]:
                ga = st.get("gpu_activity")
                if not ga:
                    continue
                out.append(f" stall {r['label']} rank{k} {st['prefill_line_utc']} -> {st['decode_line_utc']} ({st['gap_s']:.2f} s)")
                for w in ("before_prefill", "stall", "after_decode"):
                    v = ga[w]
                    cells = " ".join(
                        f"g{g}:busy{c['busy_share']:.2f}/cu{fmt(c.get('cu_occupancy_mean'), '.0f')}/sdma{fmt(c.get('sdma_share'), '.3f')}"
                        for g, c in v["gpus"].items())
                    out.append(f"   {w:<15} n={v['n_samples']:<3} {v['state']:<9} idle={','.join(v['idle_gpus']) or '-'} {cells}")
    return out


def point_table(paths, interval):
    """Per run of this tool's JSON(s): the busiest rank (largest prefill + decode time), its prefill chunks x
    median chunk time, the full-batch decode round (per rank: median full-batch Decode-line gap / interval;
    over ranks the upper median, element n // 2 of the sorted ranks with a gap) and the largest
    prefill_to_decode_gap_s max over ranks."""
    out = []
    for path in paths:
        for r in json.load(open(path)):
            R = r.get("ranks") or {}
            if not R:
                continue
            k, b = busiest_rank(R)
            chunk = b["chunk_time_s"]["median"] if b.get("chunk_time_s") else None
            rounds = {q: x["full_batch_line_gap_s"]["median"] / interval for q, x in R.items()
                      if (x.get("full_batch_line_gap_s") or {}).get("median")}
            vals = sorted(rounds.values())
            p2d = {q: x["prefill_to_decode_gap_s"]["max"] or 0.0 for q, x in R.items()}
            pk = max(p2d, key=p2d.get)
            out.append({"file": os.path.basename(path), "label": r["label"], "busiest_rank": k,
                        "prefill_chunks": b["prefill_chunks"], "chunk_median_s": chunk,
                        "chunks_x_median_s": b["prefill_chunks"] * chunk if chunk is not None else None,
                        "decode_round_s_by_rank": rounds,
                        "decode_round_s_upper_median": vals[len(vals) // 2] if vals else None,
                        "prefill_to_decode_gap_max_s": p2d[pk], "prefill_to_decode_gap_max_rank": pk,
                        "decode_log_interval": interval})
    return out


def point_table_lines(rows):
    out = ["| file | run | busiest rank | chunks x median chunk ms = s | full-batch decode round ms (upper median over "
           "ranks; per rank) | prefill->decode gap max s (rank) |", "|" + "---|" * 6]
    for x in rows:
        per = ", ".join(f"{q}:{v * 1e3:.1f}" for q, v in sorted(x["decode_round_s_by_rank"].items()))
        cm = x["chunk_median_s"]
        out.append(f"| {x['file']} | {x['label']} | {x['busiest_rank']} | {x['prefill_chunks']} x "
                   f"{fmt(None if cm is None else cm * 1e3, '.1f')} = {fmt(x['chunks_x_median_s'], '.2f')} | "
                   f"{fmt(None if x['decode_round_s_upper_median'] is None else x['decode_round_s_upper_median'] * 1e3, '.1f')}"
                   f" ({per or '-'}) | {x['prefill_to_decode_gap_max_s']:.2f} ({x['prefill_to_decode_gap_max_rank']}) |")
    return out


# --gap-table: one decomposition per engine at the same load, per part side by side (the gap table's first cells).
GAP_TIME_PARTS = ("prefill_time_s", "decode_time_s", "peer_wait_s", "idle_s", "unattributed_s")
# Where gap_parts' running_median / running_max came from (running_source names one per value).
RUNNING_SOURCES = {
    "pressure": "exact on lines: #running-req on the window's Decode lines (batch_log.py pressure JSON)",
    "gauge": "approximate: Prometheus num_running_reqs gauge over the scrapes (server metrics p50 / max)",
    "lines": "exact on lines: max #running-req over the decomposition's Prefill/Mix/Decode lines (no pressure JSON)",
    "missing": "missing: no pressure JSON, Prometheus gauge or batch line gives it"}


def _share(part):
    """The window-share key of a GAP_TIME_PARTS time part (prefill_time_s -> prefill_time_share)."""
    return part[:-2] + "_share"


def _bins_by_batch(step_ranks):
    """step_table clean_steps of every rank, collapsed by running batch (the "bsN" of a "bsN/ctx" bin): the
    n-weighted median of the bins' median step ms, with the bins' n summed and the contexts listed."""
    by = collections.defaultdict(list)
    for q, st in (step_ranks or {}).items():
        for key, b in (st.get("clean_steps") or {}).items():
            bs, _, ctx = key.partition("/")
            if bs.startswith("bs") and b.get("step_ms_median") is not None:
                by[int(bs[2:])].append((b["step_ms_median"], b["n"], f"{q}:{ctx}"))
    out = {}
    for bs, rows in sorted(by.items()):
        flat = sorted(ms for ms, n, _ in rows for _ in range(n))
        out[bs] = {"step_ms_median": flat[len(flat) // 2], "n": sum(n for _, n, _ in rows),
                   "bins": [c for _, _, c in rows]}
    return out


# The rate parts every engine's records give (gap_rates), each with whether a higher value is the faster engine. Their
# excess (gap_table rate_excess) is in seconds per serving hour per DP rank: of X's hour, the time X would not need if
# this one rate were REF's, all else equal: 3600 x (1 - X / REF) for a higher-is-better rate, 3600 x (1 - REF / X) for
# a time. rounds_per_s_per_rank and mean_round_ms are one part (the same rounds and window) and give the same excess.
RATE_PARTS = {"rounds_per_s_per_rank": True, "mean_round_ms": False, "tokens_per_round": True,
              "prefill_tokens_per_round": True, "generation_tokens_per_round": True, "round_ms_per_running": False,
              "prefill_tokens_per_s_per_rank": True, "generation_tokens_per_s_per_rank": True}
GENERATION_SOURCES = {
    "given": "exact: --gap-generation (the InferenceX aggregate's server_metrics.tokens.generation_total over the "
             "profiling window)",
    "vllm": "exact: Prometheus generation_tokens per engine, summed",
    "sglang": "exact: Prometheus decode tokens per DP rank, summed",
    "missing": "missing: TokenSpeed's Decode lines carry only the decode-only rounds' tokens; give --gap-generation"}


def gap_rates(eng, window, nranks, allr):
    """The rate parts of one side over its ranks (RATE_PARTS; mean_round_ms is gap_parts' own): every round of the
    window (TokenSpeed: Prefill/Mix rounds + decode-only rounds, SGLang: prefill + decode rounds, vLLM: its step
    records, which hold every step) per rank per second; tokens (computed prefill + generation) per round; the mean round per
    running request at the side's running median; computed prefill and generation tokens per second per rank."""
    pre, dec, gen = allr.get("prefill_rounds"), allr.get("decode_rounds"), allr.get("generation_tokens")
    rounds = dec if eng == "vllm" else (pre + dec if pre is not None and dec is not None else None)
    ptok = allr.get("prefill_tokens")
    per = lambda a, b: a / b if a is not None and b else None
    out = {"rounds_total": rounds, "rounds_source": ("vLLM step records (iteration_tokens_total records)" if eng == "vllm"
                                                     else "Prefill/Mix rounds + decode-only rounds")}
    out["rounds_per_s_per_rank"] = per(rounds, (nranks or 0) * (window or 0))
    out["tokens_per_round"] = per((ptok or 0) + gen, rounds) if gen is not None and ptok is not None else None
    out["prefill_tokens_per_round"] = per(ptok, rounds)
    out["generation_tokens_per_round"] = per(gen, rounds)
    out["round_ms_per_running"] = per(allr.get("mean_round_ms"), allr.get("running_median"))
    out["prefill_tokens_per_s_per_rank"] = per(ptok, (nranks or 0) * (window or 0))
    out["generation_tokens_per_s_per_rank"] = per(gen, (nranks or 0) * (window or 0))
    return out


def rate_excess(x, ref):
    """RATE_PARTS excess of side X over REF (gap_table's sides' "all"), seconds per serving hour per rank, ranked
    from the largest (X slowest against REF)."""
    rows = []
    for p, higher in RATE_PARTS.items():
        a, r = x.get(p), ref.get(p)
        if a and r:
            rows.append({"part": p, "x": a, "ref": r, "ratio_to_ref": a / r,
                         "excess_s_per_hour": 3600.0 * (1 - (a / r if higher else r / a))})
    return sorted(rows, key=lambda e: -e["excess_s_per_hour"])


def gap_parts(run, pressure=None, generation_tokens=None, acceptance=None):
    """Per DP rank and over the ranks, the gap table's parts of one decomposition (this tool's JSON record for one
    run, any --engine) and optionally batch_log.py pressure --json of the same log and window (its one window).
    Each part names its source: exact, approximate (how) or missing, per engine (engine_logs.parts_table).
    generation_tokens: the run's output tokens over the window summed over the ranks from another record
    (--gap-generation, e.g. the InferenceX aggregate's server generation total), for the rate parts (gap_rates).
    acceptance: the run's acceptance from another record (--gap-acceptance, e.g. the server's counters through
    manage_server.py infx-acceptance) in place of the lines' mean for "all" (acceptance_source says which)."""
    import engine_logs
    eng = run.get("engine", "tokenspeed")
    window = run.get("server_span_s")
    interval = run.get("decode_log_interval")
    # At an interval above 1 TokenSpeed's unlogged decode-only rounds' time is in unattributed_s, not decode_time_s:
    # decode_round_ms is then a lower bound and decode_round_ms_upper (decode and unattributed time over the decode
    # rounds, per rank and for all ranks) the upper.
    bracket_decode = eng == "tokenspeed" and interval and interval > 1
    sm = ((run.get("server_metrics") or {}).get("ranks") or {}) if eng == "sglang" else {}
    pr, pall = {}, {}
    if pressure:
        if len(pressure) != 1:
            raise ValueError(f"pressure JSON holds windows {sorted(pressure)}; give batch_log.py pressure --json of "
                             "the decomposition's one window")
        pw = next(iter(pressure.values()))
        pr, pall = pw.get("ranks") or {}, pw.get("all") or {}
    ranks = {}
    for q, rk in sorted((run.get("ranks") or {}).items()):
        m, p = sm.get(q) or {}, pr.get(q) or {}
        x = {k: rk.get(k) for k in GAP_TIME_PARTS + ("interval_fit_residual_s",)}
        x["prefill_rounds"] = m.get("prefill_rounds", rk.get("prefill_chunks"))
        x["prefill_tokens"] = (m.get("tokens") or {}).get("prefill_compute", rk.get("prefill_tokens"))
        if eng == "sglang":
            x["prefix_cached_share"] = m.get("prefix_cached_share")
        else:
            x["prefix_cached_share"] = rk.get("prefix_cached_share")
        x["decode_tokens"] = (m.get("tokens") or {}).get("decode", rk.get("decode_tokens_logged", rk.get("decode_tokens")))
        if eng == "sglang":
            x["decode_rounds"], x["decode_rounds_source"] = m.get("decode_rounds"), "exact: Prometheus cuda_graph_passes{mode=decode_*}"
        elif eng == "tokenspeed" and interval and rk.get("decode_lines") is not None:
            # TokenSpeed's batch logger (ts-control batch_log.rs) counts every round, Prefill/Mix included, and
            # writes a Decode line for a round whose count is a multiple of the interval only when that round is
            # decode-only: a Prefill/Mix round on such a count writes its own line instead. So one decode-only
            # round in `interval` writes a line, and the Prefill/Mix rounds are already out of the line count.
            x["decode_rounds"] = rk["decode_lines"] * interval
            x["decode_rounds_source"] = ("exact: Decode lines (one per decode round)" if interval == 1 else
                                         f"approximate: decode-only rounds = Decode lines x {interval} (the round "
                                         "counter counts every round; a Decode line is written on a count that is a "
                                         f"multiple of {interval} only when that round is decode-only)")
        elif eng == "vllm" and rk.get("step_records"):
            x["decode_rounds"] = rk["step_records"]
            x["decode_rounds_source"] = ("approximate: iteration_tokens_total records (one per engine-step stats record; "
                                         "chunked prefill rides in the same steps), round ms = window / records")
        else:
            x["decode_rounds"], x["decode_rounds_source"] = None, "missing: no per-step record"
        dr, dt_ = x["decode_rounds"], x["decode_time_s"]
        x["decode_tokens_per_round"] = x["decode_tokens"] / dr if dr and x["decode_tokens"] is not None else None
        x["decode_round_ms"] = 1e3 * dt_ / dr if dr and dt_ is not None else None
        if eng == "vllm" and rk.get("mean_step_record_s") is not None:
            x["decode_round_ms"] = 1e3 * rk["mean_step_record_s"]
        x["decode_round_ms_upper"] = (1e3 * (dt_ + (x["unattributed_s"] or 0.0)) / dr
                                      if bracket_decode and dr and dt_ is not None else None)
        # The mean round over every round of the window, Prefill/Mix and decode-only (vLLM: its step records are
        # every step already); round / acceptance is comparable with the client's inter-token latency.
        rounds = (x["prefill_rounds"] + dr) if dr is not None and x["prefill_rounds"] is not None else None
        x["mean_round_ms"] = (x["decode_round_ms"] if eng == "vllm" else
                              1e3 * window / rounds if window and rounds else None)
        x["prefill_ms_per_1k_tokens"] = (1e6 * x["prefill_time_s"] / x["prefill_tokens"]
                                         if x["prefill_time_s"] is not None and x["prefill_tokens"] else None)
        x["prefill_round_ms"] = (1e3 * x["prefill_time_s"] / x["prefill_rounds"]
                                 if x["prefill_time_s"] is not None and x["prefill_rounds"] else None)
        run_, gauge = p.get("running") or {}, m.get("running") or {}
        # Each value names the source that gave it: the pressure JSON's Decode lines, else the engine's Prometheus
        # gauge (SGLang server metrics), else (max only) the decomposition's own lines; none is missing.
        sources = []
        for key, cands in (("running_median", ((run_.get("median"), "pressure"), (gauge.get("p50"), "gauge"))),
                           ("running_max", ((run_.get("max"), "pressure"), (gauge.get("max"), "gauge"),
                                            (rk.get("max_running"), "lines")))):
            x[key], src = next(((v, s) for v, s in cands if v is not None), (None, "missing"))
            sources.append(f"{key.split('_')[1]} " + RUNNING_SOURCES[src])
        x["running_source"] = "; ".join(sources)
        if eng == "vllm":
            x["running_median"], x["running_max"] = rk.get("running_avg"), rk.get("max_running")
            x["running_source"] = "approximate: num_requests_running gauge, scrape mean (the median row) and max"
        qt = m.get("queue_time_s") or rk.get("queue_time_s") or {}
        x["queue_time_mean_s"], x["queue_time_p90_s"] = qt.get("mean"), qt.get("p90_estimate")
        x["queue_share_gt0"] = (p.get("queue") or {}).get("share_gt0")
        x["queue_max"] = (p.get("queue") or {}).get("max", rk.get("max_queue"))
        if eng == "tokenspeed":
            kv = p.get("kv") or {}
            x["kv_use_median"], x["kv_use_max"] = kv.get("active_share_median"), kv.get("active_share_max")
            x["kv_use_source"] = "exact: active pages / total pages on Decode lines"
        elif eng == "sglang":
            kv = p.get("kv_token_usage") or {}
            x["kv_use_median"], x["kv_use_max"] = kv.get("median"), kv.get("max")
            x["kv_use_source"] = "exact on lines: full token usage"
        else:
            kv = rk.get("kv_cache_usage") or {}
            x["kv_use_median"], x["kv_use_max"] = kv.get("p50"), kv.get("max")
            x["kv_use_source"] = "approximate: kv_cache_usage_perc gauge (scrapes)"
        x["acceptance"] = rk.get("avg_accept_len_line_mean", rk.get("acceptance_length"))
        ranks[q] = x
    def mean(k):
        v = [r[k] for r in ranks.values() if r.get(k) is not None]
        return sum(v) / len(v) if v else None
    def total(k):
        v = [r[k] for r in ranks.values() if r.get(k) is not None]
        return sum(v) if len(v) == len(ranks) and v else None
    allr = {k: mean(k) for k in GAP_TIME_PARTS + ("interval_fit_residual_s", "running_median", "queue_time_mean_s",
                                                    "queue_share_gt0", "kv_use_median", "acceptance")}
    for k in ("running_max", "queue_max", "kv_use_max"):
        v = [r[k] for r in ranks.values() if r.get(k) is not None]
        allr[k] = max(v) if v else None
    for k in ("prefill_rounds", "prefill_tokens", "decode_tokens", "decode_rounds"):
        allr[k] = total(k)
    allr["decode_tokens_per_round"] = (allr["decode_tokens"] / allr["decode_rounds"]
                                       if allr["decode_tokens"] is not None and allr["decode_rounds"] else None)
    dsum = total("decode_time_s")
    allr["decode_round_ms"] = (1e3 * dsum / allr["decode_rounds"] if dsum is not None and allr["decode_rounds"]
                               else mean("decode_round_ms"))
    usum = total("unattributed_s")
    allr["decode_round_ms_upper"] = (1e3 * (dsum + usum) / allr["decode_rounds"]
                                     if bracket_decode and dsum is not None and usum is not None
                                     and allr["decode_rounds"] else None)
    allr["mean_round_ms"] = (1e3 * window * len(ranks) / (allr["prefill_rounds"] + allr["decode_rounds"])
                             if eng != "vllm" and window and allr["prefill_rounds"] is not None
                             and allr["decode_rounds"] else mean("mean_round_ms"))
    psum = total("prefill_time_s")
    allr["prefill_ms_per_1k_tokens"] = 1e6 * psum / allr["prefill_tokens"] if psum is not None and allr["prefill_tokens"] else None
    allr["prefill_round_ms"] = 1e3 * psum / allr["prefill_rounds"] if psum is not None and allr["prefill_rounds"] else None
    if eng == "sglang":
        tk = {q: (sm.get(q) or {}).get("tokens") or {} for q in ranks}
        c = sum(t.get("prefill_cache", 0) for t in tk.values())
        n = sum(t.get("prefill_compute", 0) for t in tk.values())
        allr["prefix_cached_share"] = c / (c + n) if c + n else None
    elif eng == "vllm":
        c = sum(rk.get("prefix_cached_tokens") or 0 for rk in run["ranks"].values())
        n = sum(rk.get("prefill_tokens") or 0 for rk in run["ranks"].values())
        allr["prefix_cached_share"] = c / (c + n) if c + n else None
    else:
        allr["prefix_cached_share"] = pall.get("cached_share")
    for k in GAP_TIME_PARTS:
        allr[_share(k)] = allr[k] / window if allr[k] is not None and window else None
    if generation_tokens is not None:
        allr["generation_tokens"], allr["generation_tokens_source"] = generation_tokens, GENERATION_SOURCES["given"]
    elif eng in ("vllm", "sglang") and allr["decode_tokens"] is not None:
        allr["generation_tokens"], allr["generation_tokens_source"] = allr["decode_tokens"], GENERATION_SOURCES[eng]
    else:
        allr["generation_tokens"], allr["generation_tokens_source"] = None, GENERATION_SOURCES["missing"]
    if acceptance is not None:
        allr["acceptance_lines"], allr["acceptance"] = allr["acceptance"], acceptance
        allr["acceptance_source"] = "given: --gap-acceptance (e.g. the server counters, manage_server.py infx-acceptance)"
    else:
        allr["acceptance_source"] = "lines: mean of the Decode lines' avg_accept_len (or the engine's acceptance_length)"
    allr.update(gap_rates(eng, window, len(ranks), allr))
    fit = run.get("interval_fit") or {}
    return {"label": run.get("label"), "engine": eng, "window_s": window, "decode_log_interval": interval,
            "ranks": ranks, "all": allr, "step_by_batch": _bins_by_batch((run.get("step_table") or {}).get("ranks")),
            "interval_fit": {"valid": fit.get("valid"), "invalid_reasons": fit.get("invalid_reasons"),
                             "coef_s": fit.get("coef_s"), "r2": fit.get("r2")} if fit else None,
            "parts_source": {p["part"]: p[eng] for p in engine_logs.parts_table()}}


def gap_table(specs, generation=None, acceptance=None):
    """specs: [(label, decomposition JSON path, pressure JSON path or None)], the first the reference (REF). Per
    part every label's value over the ranks, X / REF for every later label, decode rounds at matched running batch
    (clean Decode-line steps of the same batch in both, and each interval fit's decode round at REF's median
    running batch), per later label the time part whose window share exceeds REF's most (largest_excess), and the
    rate parts every engine gives (RATE_PARTS) with their excess over REF in seconds per serving hour per rank,
    ranked (rate_excess). generation: {label: output tokens over the window} (--gap-generation); acceptance:
    {label: acceptance} (--gap-acceptance)."""
    generation = generation or {}
    acceptance = acceptance or {}
    unknown = sorted(set(generation) - {label for label, _, _ in specs})
    if unknown:
        raise ValueError(f"--gap-generation names labels {unknown} that no --gap-table gives")
    unknown = sorted(set(acceptance) - {label for label, _, _ in specs})
    if unknown:
        raise ValueError(f"--gap-acceptance names labels {unknown} that no --gap-table gives")
    sides = []
    for label, path, ppath in specs:
        with open(path) as f:
            runs = json.load(f)
        if len(runs) != 1:
            raise ValueError(f"--gap-table {label}: {path} holds {len(runs)} runs; give a one-run decomposition")
        pressure = None
        if ppath:
            with open(ppath) as f:
                pressure = json.load(f)
        g = gap_parts(runs[0], pressure, generation.get(label), acceptance.get(label))
        g["label"], g["file"], g["sha256"] = label, path, sha256(path)
        sides.append(g)
    ref = sides[0]
    rows = []
    keys = (["window_s"] + [k for p in GAP_TIME_PARTS for k in (p, _share(p))] +
            ["interval_fit_residual_s", "prefill_rounds", "prefill_tokens", "prefill_round_ms", "prefill_ms_per_1k_tokens",
             "decode_rounds", "decode_tokens", "decode_tokens_per_round", "decode_round_ms", "decode_round_ms_upper", "mean_round_ms",
             "running_median",
             "running_max", "queue_time_mean_s", "queue_share_gt0", "queue_max", "kv_use_median", "kv_use_max",
             "prefix_cached_share", "acceptance", "generation_tokens", "rounds_total"] + [p for p in RATE_PARTS if p != "mean_round_ms"])
    for k in keys:
        vals = [s["window_s"] if k == "window_s" else s["all"].get(k) for s in sides]
        ratio = [v / vals[0] if v is not None and vals[0] else None for v in vals[1:]]
        rows.append({"part": k, "values": vals, "ratio_to_ref": ratio})
    matched = []
    for bs in sorted(set(ref["step_by_batch"]) & set().union(*(set(s["step_by_batch"]) for s in sides[1:]))):
        vals = [s["step_by_batch"].get(bs, {}).get("step_ms_median") for s in sides]
        matched.append({"running": bs, "step_ms": vals, "n": [s["step_by_batch"].get(bs, {}).get("n") for s in sides],
                        "ratio_to_ref": [v / vals[0] if v is not None and vals[0] else None for v in vals[1:]]})
    at = ref["all"].get("running_median")
    fit_round = []
    for s in sides:
        c = (s.get("interval_fit") or {}).get("coef_s") or {}
        fit_round.append(1e3 * (c["decode_round"] + c["decode_per_running"] * at)
                         if at is not None and "decode_round" in c else None)
    excess = []
    for s in sides[1:]:
        d = {p: (s["all"][_share(p)] - ref["all"][_share(p)]) * s["window_s"]
             for p in GAP_TIME_PARTS if s["all"].get(_share(p)) is not None and ref["all"].get(_share(p)) is not None}
        top = max(d, key=d.get) if d else None
        excess.append({"label": s["label"], "excess_s_at_ref_share": d, "largest": top})
    rates = [{"label": s["label"], "parts": rate_excess(s["all"], ref["all"])} for s in sides[1:]]
    return {"labels": [s["label"] for s in sides], "sides": sides, "rows": rows, "matched_batch_steps": matched,
            "fit_decode_round_ms_at_ref_running_median": {"running": at, "ms": fit_round,
                                                            "valid": [(s.get("interval_fit") or {}).get("valid") for s in sides]},
            "largest_excess": excess, "rate_excess": rates}


def aggregate_generation_tokens(path):
    """Output tokens over the profiling window of an InferenceX aggregate (agentic-cN.json): the server's generation
    total (server_metrics.tokens.generation_total). Refused when absent. Note: a vLLM run scraped at the router and
    the engine counts each engine twice there; its decomposition's Prometheus parts are exact instead."""
    with open(path) as f:
        agg = json.load(f)
    v = ((agg.get("server_metrics") or {}).get("tokens") or {}).get("generation_total")
    if v is None:
        raise ValueError(f"{path}: no server_metrics.tokens.generation_total")
    return float(v)


def gap_table_markdown(res):
    L = res["labels"]
    tail = lambda cells: "".join(f" {c} |" for c in cells)
    out = ["| part (mean over DP ranks; tokens and rounds summed) |" + tail(L) + tail(f"{x} / {L[0]}" for x in L[1:]),
           "|" + "---|" * (1 + 2 * len(L) - 1)]
    for r in res["rows"]:
        spec = ".4f" if r["part"].endswith("share") or r["part"] in ("acceptance", "kv_use_median", "kv_use_max",
                                                                       "queue_share_gt0", "prefix_cached_share") else ".2f"
        out.append(f"| {r['part']} |" + tail(fmt(v, spec) for v in r["values"]) +
                   tail(fmt(v, ".3f") for v in r["ratio_to_ref"]))
    out += ["", "| running batch |" + tail(f"{x} step ms (n)" for x in L) + tail(f"{x} / {L[0]}" for x in L[1:]),
            "|" + "---|" * (1 + 2 * len(L) - 1)]
    for m in res["matched_batch_steps"]:
        out.append(f"| {m['running']} |" + tail(f"{fmt(v, '.2f')} ({n or 0})" for v, n in zip(m["step_ms"], m["n"]))
                   + tail(fmt(v, ".3f") for v in m["ratio_to_ref"]))
    f = res["fit_decode_round_ms_at_ref_running_median"]
    out += ["", f"interval-fit decode round at running {fmt(f['running'], '.1f')} (REF's median): " +
            ", ".join(f"{x} {fmt(v, '.2f')} ms (fit valid: {ok})" for x, v, ok in zip(L, f["ms"], f["valid"]))]
    for e in res["largest_excess"]:
        out.append(f"largest excess of {e['label']} over {L[0]} (share difference x {e['label']}'s window, s per rank): "
                   + ", ".join(f"{k} {v:+.1f}" for k, v in sorted(e["excess_s_at_ref_share"].items(), key=lambda kv: -kv[1]))
                   + f" -> {e['largest']}")
    for e in res.get("rate_excess", []):
        out += ["", f"rate parts of {e['label']} against {L[0]}, ranked by excess (seconds per serving hour per rank: "
                "3600 x (1 - X / REF), a time 3600 x (1 - REF / X); rounds/s and mean round ms are one part)",
                f"| rank | part | {e['label']} | {L[0]} | {e['label']} / {L[0]} | excess s per hour |", "|---|---|---|---|---|---|"]
        for i, r in enumerate(e["parts"], 1):
            out.append(f"| {i} | {r['part']} | {fmt(r['x'], '.4g')} | {fmt(r['ref'], '.4g')} | {r['ratio_to_ref']:.3f} | "
                       f"{r['excess_s_per_hour']:+.1f} |")
    return "\n".join(out) + "\n"


# --prefill-rounds-from-lines: at --decode-log-interval 1 every round writes its batch line at dispatch, and TokenSpeed's
# overlap scheduler dispatches round i+1 once round i-1's results are in, so the gap after the rank's next line (round
# i+1's) is round i's time (batch_log.ROUND_LAG = 1, as batch_log.py gate and e2e_decompose.py --step-kinds time a
# round). A Prefill/Mix round is booked whole, its resident decode rows with it, as one mixed round of prefill; every
# other gap keeps the line rules of a decode round. By default a Prefill/Mix -> Decode gap is prefill only up to the
# rank's median Prefill/Mix -> Prefill/Mix gap for the chunk size; when Prefill/Mix rounds rarely follow each other (an
# attention-DP gate of 14/14, one prompt round in about 15) that median comes from a few short gaps, and the long Mix
# rounds' time is counted as decode: r16-confirm's gate-14 32k hour read prefill_time_s 15.81 and prefill round 9.11 ms
# where batch_log.py gate showed 1,744 Mix rounds at a 966.6 ms median. Taking the gap after the Prefill/Mix line's
# own (lag 0) still read the decode-sized gap before the Mix round ran: r17-hour's rank 0 read prefill_time_s 130.16
# over 1,788 Prefill/Mix lines (about 71 ms each) where gate showed 1,799 Mix rounds at a 952.2 ms median.
PREFILL_ROUNDS_FROM_LINES_RULE = ("a Prefill/Mix round's time is the rank's gap after the next line (batch_log.ROUND_LAG "
                                  "1, the overlap scheduler's lag), booked whole as prefill with its resident decode "
                                  "rows (--prefill-rounds-from-lines, at --decode-log-interval 1; batch_log.py gate's "
                                  "rounds)")


def decompose(log, req_prompt=None, start_min_tokens=512, out_tokens=None, window=None, decode_log_interval=None,
              events=None, count_rule="tokenspeed", prefill_rounds_from_lines=False):
    """window=(t0, t1) epoch seconds overrides the run start/end rules (e.g. an AIPerf profile window).
    decode_log_interval (rounds per Decode line): above 1, the excess of a Prefill/Mix -> Prefill/Mix gap over
    the rank's median chunk time for that chunk size is hidden decode or unattributed, not prefill (module
    docstring); None or 1 counts the whole gap as prefill. events: the log's parsed events when they are not
    TokenSpeed's (--engine sglang: engine_logs.parse_sglang_lines), with count_rule the engine's round count rule of
    batch_log.interval_fit. prefill_rounds_from_lines (--prefill-rounds-from-lines, PREFILL_ROUNDS_FROM_LINES_RULE;
    needs decode_log_interval 1): each gap is the time of the round one line before it (ROUND_LAG), and a
    Prefill/Mix round's gap is prefill whole, its resident decode rows included, as batch_log.py gate counts it, in
    place of the chunk median that otherwise bounds a Prefill/Mix -> Decode gap; a gap that times a decode round
    keeps the line rules (decode, or at most one decode interval before a Prefill/Mix line and the rest idle)."""
    if prefill_rounds_from_lines and decode_log_interval != 1:
        raise ValueError("prefill rounds from lines need --decode-log-interval 1 (every round writes its line)")
    hide = decode_log_interval is not None and decode_log_interval > 1
    ev = parse_lines(open(log, errors="replace")) if events is None else events
    fin = [e for e in ev if e["kind"] == "Finish"]
    if req_prompt is None:  # most common prompt length among finished requests >= 1000 tokens
        c = collections.Counter(int(e["stats"].get("prompt_tokens", 0)) for e in fin
                                if int(e["stats"].get("prompt_tokens", 0)) >= 1000)
        req_prompt = c.most_common(1)[0][0] if c else None
    run_fin = [e for e in fin if req_prompt and int(e["stats"].get("prompt_tokens", 0)) == req_prompt]
    batch = [e for e in ev if e["kind"] in ("Prefill", "Mix", "Decode") and e["ts"] is not None]
    starts = [e["ts"] for e in batch if e["kind"] in ("Prefill", "Mix") and e.get("new_token", 0) >= start_min_tokens]
    if window:
        t0, t1 = window
    else:
        t0 = min(starts)
        t1 = max(e["ts"] for e in run_fin) if run_fin else max(e["ts"] for e in batch)
    if out_tokens is None:
        out_tokens = statistics.median([int(e["stats"]["output_tokens"]) for e in run_fin]) if run_fin else 0
    allbatch = batch
    batch = [e for e in batch if t0 <= e["ts"] <= t1]
    ranks = sorted({e["dp_rank"] for e in batch})
    res = {"log": log, "log_sha256": sha256(log), "request_prompt_tokens": req_prompt,
           "requests_finished_in_log": len(run_fin), "output_tokens_per_request": out_tokens,
           "run_start_utc_epoch": t0, "run_end_utc_epoch": t1, "server_span_s": t1 - t0,
           "run_start_rule": "given window" if window else f"first Prefill/Mix line with #new-token >= {start_min_tokens}",
           "run_end_rule": "given window" if window else f"last 'Finish! RequestStats' line with prompt_tokens == {req_prompt}",
           "decode_log_interval": decode_log_interval,
           **({"prefill_round_rule": PREFILL_ROUNDS_FROM_LINES_RULE} if prefill_rounds_from_lines else {}),
           "prefill_gap_rule": ("Prefill/Mix -> Prefill/Mix gap: min(gap, chunk median) prefill, excess hidden decode "
                                "(Finish line in the gap) or unattributed" if hide else
                                "Prefill/Mix -> Prefill/Mix gap: whole gap prefill"),
           "warnings": [], "ranks": {}}
    # decode log interval > 1: batch_log.py interval-fit over the same window; where valid, its own prefill,
    # peer-wait and decode replace the line rule inside its kept intervals (module docstring)
    ifit = interval_fit(ev, t0, t1 + 1e-6, decode_log_interval, count_rule=count_rule) if hide else None
    use_fit = bool(ifit and ifit["valid"])
    res["interval_fit"] = None if ifit is None else {
        k: v for k, v in ifit.items() if k not in ("kept_spans", "split")}
    if run_fin:
        st = [e["stats"] for e in run_fin]
        res["requeststats"] = {
            "n": len(st), "prompt_tokens": dict(collections.Counter(int(s["prompt_tokens"]) for s in st)),
            "output_tokens": dict(collections.Counter(int(s["output_tokens"]) for s in st)),
            "cache_tokens": dict(collections.Counter(int(s["cache_tokens"]) for s in st)),
            "prefill_ms_mean": statistics.mean(float(s.get("prefill_ms", 0)) for s in st),
            "prefill_ms_median": statistics.median(float(s.get("prefill_ms", 0)) for s in st),
            "decode_tps_mean": statistics.mean(float(s.get("decode_tps", 0)) for s in st),
            "acc_len_mean": (statistics.mean(float(s["acc_len"]) for s in st if isinstance(s.get("acc_len"), float))
                             if any(isinstance(s.get("acc_len"), float) for s in st) else None)}
        accs = [float(s["acc_len"]) for s in st if isinstance(s.get("acc_len"), float)]
        if accs:
            res["requeststats"]["acc_len"] = {"median": statistics.median(accs), "min": min(accs), "max": max(accs),
                                              "n_below_3": sum(1 for x in accs if x < 3)}
    for r in ranks:
        L = [e for e in batch if e["dp_rank"] == r]
        Lall = [e for e in allbatch if e["dp_rank"] == r]
        pf = [e for e in L if e["kind"] in ("Prefill", "Mix")]
        dec = [e for e in L if e["kind"] == "Decode"]
        ptok = sum(e.get("new_token", 0) - (e.get("running", 0) - e.get("new_seq", 0) if e["kind"] == "Mix" else 0) for e in pf)
        nreq = round(ptok / req_prompt, 2) if req_prompt else None
        # chunk time by chunk size from Prefill->Prefill gaps
        bysize = collections.defaultdict(list); gaps = []
        # window mode (agentic runs of variable-length requests): a Finish line between two lines of a
        # single-rank log ends a request there, so the gap is not one chunk (or one log interval of decode)
        fts = sorted(e["ts"] for e in fin if e["ts"] is not None) if (window and len(ranks) == 1) else []
        def last_finish(x, y):
            i = bisect.bisect_left(fts, y) - 1
            return fts[i] if i >= 0 and fts[i] > x else None
        def all_finished(a, b):  # last Finish in (a, b) when every request running at a finished there
            n = bisect.bisect_left(fts, b["ts"]) - bisect.bisect_right(fts, a["ts"])
            return last_finish(a["ts"], b["ts"]) if n and n >= max(a.get("running", 1), 1) else None
        for a, b in zip(L, L[1:]):
            g = b["ts"] - a["ts"]; gaps.append((a, b, g))
            if a["kind"] in ("Prefill", "Mix") and b["kind"] in ("Prefill", "Mix") and last_finish(a["ts"], b["ts"]) is None:
                bysize[a.get("new_token", 0)].append(g)
        allc = [g for v in bysize.values() for g in v]
        cmed_all = statistics.median(allc) if allc else 0.0
        def cmed(n):
            v = bysize.get(n)
            return statistics.median(v) if v and len(v) >= 3 else cmed_all
        dd = [g for a, b, g in gaps if a["kind"] == "Decode" and b["kind"] == "Decode"]
        dmed = statistics.median(dd) if dd else None
        tp = td = gap_idle = 0.0; nb = 0; stall_n = 0; stall_s = 0.0
        pgx = {"n_gaps": 0, "unattributed_s": 0.0, "n_hidden_decode_gaps": 0, "hidden_decode_s": 0.0}
        fsplit = {"n": 0, "from_prefill": 0, "prefill_s": 0.0, "decode_s": 0.0, "idle_s": 0.0}
        p2d = []  # (gap, last Prefill/Mix line, first Decode line) per prefill->decode boundary
        spans = ifit["kept_spans"].get(str(r), []) if use_fit else []
        span_t0 = [s for s, _ in spans]
        cov = [0.0, 0.0, 0.0]  # the line rule's prefill, decode and unattributed inside the fit's kept intervals
        for i, (a, b, g) in enumerate(gaps):
            before = (tp, td, pgx["unattributed_s"])
            lf = all_finished(a, b) if fts else None
            # the round this gap times: the line before a (ROUND_LAG), a itself for the rank's first gap
            rnd = gaps[i - 1][0] if i else a
            if lf is None and prefill_rounds_from_lines:
                if rnd["kind"] in ("Prefill", "Mix"):
                    tp += g
                elif b["kind"] == "Decode" or dmed is None:
                    td += g
                else:  # a decode round, then waiting for arrivals before a Prefill/Mix dispatch
                    c = min(g, dmed); td += c; gap_idle += g - c
                if a["kind"] in ("Prefill", "Mix") and b["kind"] not in ("Prefill", "Mix"):
                    nb += 1; p2d.append((g, a, b))
            elif lf is not None:  # requests ended at lf: [a, lf] is its chunk and/or decode, (lf, b] waits for arrivals
                c = min(lf - a["ts"], cmed(a.get("new_token", 0))) if a["kind"] in ("Prefill", "Mix") else 0.0
                tp += c; td += lf - a["ts"] - c; gap_idle += b["ts"] - lf
                fsplit["n"] += 1; fsplit["from_prefill"] += a["kind"] in ("Prefill", "Mix")
                fsplit["prefill_s"] += c; fsplit["decode_s"] += lf - a["ts"] - c; fsplit["idle_s"] += b["ts"] - lf
                if a["kind"] in ("Prefill", "Mix") and b["kind"] not in ("Prefill", "Mix"):
                    nb += 1
            elif a["kind"] in ("Prefill", "Mix"):
                if b["kind"] in ("Prefill", "Mix"):
                    c = cmed(a.get("new_token", 0))
                    if g > 2 * c:
                        stall_n += 1; stall_s += g - c
                    if hide and g > c:  # unlogged decode rounds may sit in the excess
                        tp += c; pgx["n_gaps"] += 1
                        if fts and last_finish(a["ts"], b["ts"]) is not None:  # a request ended in the gap
                            td += g - c; pgx["n_hidden_decode_gaps"] += 1; pgx["hidden_decode_s"] += g - c
                        else:
                            pgx["unattributed_s"] += g - c
                    else:
                        tp += g
                else:
                    c = min(g, cmed(a.get("new_token", 0)))
                    tp += c; td += g - c; nb += 1
                    p2d.append((g, a, b))
            elif b["kind"] == "Decode" or dmed is None:
                td += g
            else:  # Decode -> Prefill/Mix: at most one log interval of decode, rest waiting for arrivals
                c = min(g, dmed); td += c; gap_idle += g - c
            i = bisect.bisect_right(span_t0, a["ts"]) - 1
            if i >= 0 and b["ts"] <= spans[i][1]:  # the gap lies in a kept Decode-line interval of the fit
                for j, v in enumerate((tp, td, pgx["unattributed_s"])):
                    cov[j] += v - before[j]
        # decode tokens accounted by Decode lines (gap measured from the previous Decode line of the rank, any time)
        prev = None; acc_tok = 0.0; unref = 0
        for e in Lall:
            if e["kind"] != "Decode":
                continue
            if t0 <= e["ts"] <= t1:
                if prev is not None:  # gen throughput x time since previous Decode line = tokens (exact up to rounding)
                    acc_tok += e.get("gen_tput", 0.0) * (e["ts"] - prev["ts"])
                else:
                    unref += 1  # logger start time unknown: tokens not counted
            prev = e
        dec_tok_expected = (nreq or 0) * max(out_tokens - 1, 0)
        last = L[-1]
        if last["kind"] in ("Prefill", "Mix"):
            c = cmed(last.get("new_token", 0)); tp += c; tail_start = last["ts"] + c
        else:
            tail_start = last["ts"]
        last_tput = dec[-1].get("gen_tput") if dec else None
        remaining = max(dec_tok_expected - acc_tok, 0.0)
        tail = remaining / last_tput if last_tput else 0.0
        rank_end_uncapped = tail_start + tail
        rank_end = min(t1, rank_end_uncapped)
        td += max(rank_end - tail_start, 0.0)
        span = t1 - t0
        unattr = pgx["unattributed_s"]
        idle = span - tp - td - unattr
        peer = resid = 0.0; rank_fit = None
        if spans:  # valid fit: inside its kept intervals the fit's split replaces the line rule's; idle is kept
            s = ifit["split"][str(r)]
            own = sum(s["prefill_s"].values())
            rank_fit = {"line_rule": {"prefill_time_s": tp, "decode_time_s": td, "unattributed_s": unattr},
                        "covered_s": s["time_s"], "intervals": s["intervals"],
                        "line_rule_covered": {"prefill_s": cov[0], "decode_s": cov[1], "unattributed_s": cov[2]},
                        "own_prefill_s": own, "own_prefill_terms_s": s["prefill_s"], "peer_wait_s": s["peer_wait_s"],
                        "decode_s": s["decode_s"], "rounds": {"prefill": s["prefill_rounds"],
                                                              "peer_wait": s["peer_wait_rounds"],
                                                              "decode": s["decode_rounds"]}}
            peer = s["peer_wait_s"]
            resid = sum(cov) - (own + peer + s["decode_s"])
            tp, td, unattr = tp - cov[0] + own, td - cov[1] + s["decode_s"], unattr - cov[2]
        bs = [e.get("running", 0) for e in dec]
        dts = [g for a, b, g in gaps if a["kind"] == "Decode"]
        # time-weighted decode batch size (decode lines hold until next line)
        tw = collections.Counter()
        for a, b, g in gaps:
            if a["kind"] == "Decode":
                tw[a.get("running", 0)] += g
        acc = [e.get("avg_accept_len") for e in dec if e.get("avg_accept_len") is not None]
        full = max(bs) if bs else 0
        # consecutive Decode lines at the full batch with no Prefill/Mix line between them
        fb = [(g, b) for a, b, g in gaps if a["kind"] == b["kind"] == "Decode"
              and a.get("running") == full and b.get("running") == full]
        fb_g = [g for g, _ in fb]
        fb_acc = [b["avg_accept_len"] for _, b in fb if b.get("avg_accept_len") is not None]
        res["ranks"][str(r)] = {
            "max_running": max((e.get("running", 0) for e in L), default=0),
            "max_queue_on_decode_lines": max((e.get("queue", 0) for e in dec), default=0),
            "full_batch": full,
            "full_batch_line_gap_s": {"n": len(fb_g), "median": statistics.median(fb_g) if fb_g else None,
                                      "min": min(fb_g, default=None), "max": max(fb_g, default=None)},
            "full_batch_accept_len_line_mean": statistics.mean(fb_acc) if fb_acc else None,
            "first_line_lag_s": L[0]["ts"] - t0, "last_line_s": last["ts"] - t0,
            "estimated_rank_end_s": rank_end - t0, "end_lag_s": t1 - rank_end,
            "prefill_chunks": len(pf), "prefill_tokens": ptok, "requests_by_prefill_tokens": nreq,
            "chunk_tokens_hist": dict(collections.Counter(e.get("new_token", 0) for e in pf)),
            "chunk_time_s": {"median": cmed_all, "p10": percentile(allc, .1), "p90": percentile(allc, .9), "n": len(allc)},
            "chunk_time_by_size_median_s": {str(k): statistics.median(v) for k, v in sorted(bysize.items())},
            "prefill_time_s": tp, "prefill_time_chunk_model_s": len(pf) * cmed_all,
            "prefill_overhead_vs_chunk_model_s": tp - len(pf) * cmed_all, "prefill_tok_per_s_while_prefilling": ptok / tp if tp else None,
            "prefill_to_decode_boundaries": nb,
            "decode_time_s": td, "decode_tokens_expected": dec_tok_expected,
            "decode_tokens_logged": acc_tok, "decode_tok_per_s_while_decoding": dec_tok_expected / td if td else None,
            "decode_lines": len(dec), "decode_batch_size_lines": dict(collections.Counter(bs)),
            "decode_batch_size_time_weighted_s": {str(k): v for k, v in sorted(tw.items())},
            "avg_accept_len_line_mean": statistics.mean(acc) if acc else None,
            "idle_s": idle, "idle_between_waves_s": gap_idle, "idle_start_end_s": idle - gap_idle, "span_s": span,
            "decode_line_interval_median_s": dmed, "decode_lines_without_reference": unref,
            "estimated_rank_end_uncapped_s": rank_end_uncapped - t0, "tail_after_last_line_s": tail,
            "prefill_stalls": {"n_gaps_gt_2x_median": stall_n, "excess_s": stall_s},
            "unattributed_s": unattr,
            # --decode-log-interval > 1 with a valid interval fit (else 0.0 / None): peer-wait (decode rounds lasting
            # a peer's prefill chunk), the covered time the fit leaves unexplained (signed), the fit's per-rank figures
            "peer_wait_s": peer, "interval_fit_residual_s": resid, "interval_fit": rank_fit,
            # Prefill/Mix -> Prefill/Mix gaps above the chunk median with --decode-log-interval > 1 (None otherwise)
            "prefill_gap_excess": pgx if hide else None,
            "finish_split_gaps": fsplit if fts else None,
            # a request stalled between its last prefill chunk and its first decode round shows as a long
            # Prefill/Mix -> Decode gap: at most one chunk plus one Decode-line interval is expected
            "prefill_to_decode_gap_s": prefill_to_decode_gaps(p2d, cmed, dmed),
            "fractions": {"prefill": tp / span, "decode": td / span, "idle": idle / span,
                          "unattributed": unattr / span, "peer_wait": peer / span,
                          "interval_fit_residual": resid / span}}
    R = res["ranks"].values()
    if hide:
        ex = sum(x["prefill_gap_excess"]["unattributed_s"] + x["prefill_gap_excess"]["hidden_decode_s"] for x in R)
        if ex > 0:
            res["warnings"].append(
                f"decode log interval {decode_log_interval} > 1: {ex:.2f} s of Prefill/Mix -> Prefill/Mix gaps above "
                "the chunk median are reported as hidden decode or unattributed_s, not prefill; for an exact split decompose "
                "the log of a server started with --decode-log-interval 1, at --decode-log-interval 1")
        if use_fit:
            res["warnings"].append(
                f"interval fit valid (R2 {ifit['r2']:.3f}, {ifit['n']} intervals): inside its kept intervals prefill, "
                "decode and peer_wait_s are batch_log.py interval-fit's, unattributed_s the line rule's outside them")
        elif ifit is not None:
            res["warnings"].append("interval fit not valid (" + "; ".join(ifit["invalid_reasons"])
                                   + "): unattributed_s stays the line rule's")
    elif decode_log_interval is None and any(x["prefill_chunks"] > 1 for x in R):
        res["warnings"].append(
            "decode log interval not given: Prefill/Mix -> Prefill/Mix gaps are counted whole as prefill, an upper "
            "bound unless the log was written with --decode-log-interval 1 (give --decode-log-interval N)")
    res["sum"] = {"prefill_tokens": sum(x["prefill_tokens"] for x in R),
                  "requests_by_prefill_tokens": [x["requests_by_prefill_tokens"] for x in R],
                  "max_rank_prefill_plus_decode_s": max(x["prefill_time_s"] + x["decode_time_s"] for x in R),
                  "mean_prefill_time_s": statistics.mean(x["prefill_time_s"] for x in R),
                  "mean_decode_time_s": statistics.mean(x["decode_time_s"] for x in R),
                  "mean_idle_s": statistics.mean(x["idle_s"] for x in R)}
    res["sum"]["max_rank_prefill_plus_decode_plus_between_wave_idle_s"] = max(
        x["prefill_time_s"] + x["decode_time_s"] + x["idle_between_waves_s"] for x in R)
    if window:  # the window's Finish lines (and those up to 1 s after it)
        wfin = [e for e in fin if e["ts"] and window[0] <= e["ts"] <= window[1] + 1.0]
        accs = [float(e["stats"]["acc_len"]) for e in wfin if isinstance(e["stats"].get("acc_len"), float)
                and e["stats"]["acc_len"] > 0]
        res["window_finish_lines"] = {"n": len(wfin), "acc_len_mean_nonzero": statistics.mean(accs) if accs else None,
                                      "n_acc_len_zero": sum(1 for e in wfin if e["stats"].get("acc_len") == 0)}
    return res


CTX_EDGES = (0, 32768, 65536, 131072, 262144, 524288, 1048576 + 64)


def ctx_bucket(n):
    for lo, hi in zip(CTX_EDGES, CTX_EDGES[1:]):
        if lo <= n < hi:
            return f"{lo // 1024}k-{hi // 1024}k"
    return "other"


def step_table(log, interval, window=None, long_factor=1.5, events=None, prefill_rounds_from_lines=False):
    """Decode round time from consecutive Decode lines of one rank (one line per `interval` rounds).

    A gap is "clean" when no Prefill/Mix line of ANY rank lies between the two lines (with attention DP and
    expert-parallel MoE, another rank's prefill round holds every rank's decode round) and the running batch is
    the same at both lines; clean gaps are binned by (running batch, context bucket of avg_seq_len) and give
    step_ms = gap / interval. A gap that holds other ranks' Prefill/Mix lines is "prefill-held": its excess over
    interval x the clean median step of its bin is decode stall caused by prefill. Also per rank: Prefill/Mix
    rounds dispatched while decode requests were resident (#running-req > #new-seq) and their chunk time
    (gap to the rank's next line when that is a Prefill/Mix line, else the median chunk gap; with
    prefill_rounds_from_lines the round's time at ROUND_LAG, the gap after the rank's next line, as decompose books
    it under PREFILL_ROUNDS_FROM_LINES_RULE). clean_all pools
    a rank's clean gaps over its bins (n, median, p10, p90, min, max step ms, accepted tokens per round).

    mix_rounds (per rank): with mixed rounds every decode round rides in a Mix line, so there may be no clean
    Decode gap at all; each gap from a Mix line to the rank's next line when that is a Mix line too is a round,
    binned by (decode rows = #running-req - #new-seq, context bucket), with the full-budget rounds (#new-token
    equal to the window's largest) pooled apart. At --decode-log-interval N > 1 such a gap can also hold decode
    rounds logged by no line, so read it as an upper bound there. no_clean_reason says why clean_all is empty."""
    ev = [e for e in (parse_lines(open(log, errors="replace")) if events is None else events)
          if e["kind"] in ("Prefill", "Mix", "Decode") and e["ts"]]
    if window:
        ev = [e for e in ev if window[0] <= e["ts"] <= window[1]]
    pts = sorted(e["ts"] for e in ev if e["kind"] in ("Prefill", "Mix"))
    def n_prefill_between(a, b):
        return bisect.bisect_left(pts, b) - bisect.bisect_right(pts, a)
    out = {"log": log, "decode_log_interval": interval, "window": window, "ranks": {}}
    clean_all = collections.defaultdict(list); held = []
    for r in sorted({e["dp_rank"] for e in ev}):
        L = [e for e in ev if e["dp_rank"] == r]
        bins = collections.defaultdict(list); acc = collections.defaultdict(list)
        clean_at = collections.defaultdict(list); held_r = []
        pp = [g for a, b, g in ((a, b, b["ts"] - a["ts"]) for a, b in zip(L, L[1:]))
              if a["kind"] in ("Prefill", "Mix") and b["kind"] in ("Prefill", "Mix")]
        cmed = statistics.median(pp) if pp else 0.0
        pf_res_n = 0; pf_res_s = 0.0; pf_res_tok = 0
        post_prefill = 0
        for i, (a, b) in enumerate(zip(L, L[1:])):
            g = b["ts"] - a["ts"]
            if a["kind"] in ("Prefill", "Mix") and a.get("running", 0) > a.get("new_seq", 0):
                pf_res_n += 1; pf_res_tok += a.get("new_token", 0)
                if prefill_rounds_from_lines:  # the gap after the next line, when the window holds it
                    pf_res_s += L[i + 2]["ts"] - b["ts"] if i + 2 < len(L) else min(g, cmed)
                else:
                    pf_res_s += g if b["kind"] in ("Prefill", "Mix") else min(g, cmed)
            if a["kind"] != "Decode" or b["kind"] != "Decode":
                continue
            k = (b.get("running", 0), ctx_bucket(b.get("avg_seq_len", 0)))
            # lines are logged at dispatch and the overlap schedule dispatches a round before the previous
            # one finishes, so the first Decode gap after a Prefill/Mix line (of any rank) can hold that
            # prefill's execution: kept out of the clean bins
            prev_t = L[i - 1]["ts"] if i > 0 else a["ts"] - 1e9
            if i > 0 and L[i - 1]["kind"] in ("Prefill", "Mix"):
                post_prefill += 1; continue
            if n_prefill_between(prev_t, a["ts"]) > 0 and n_prefill_between(a["ts"], b["ts"]) == 0:
                post_prefill += 1; continue
            if n_prefill_between(a["ts"], b["ts"]) == 0 and a.get("running") == b.get("running"):
                bins[k].append(g / interval * 1e3); clean_at[k].append((b["ts"], g))
                if b.get("avg_accept_len") is not None:
                    acc[k].append(b["avg_accept_len"])
                clean_all[k].append(g / interval * 1e3)
            elif n_prefill_between(a["ts"], b["ts"]) > 0:
                held_r.append((k, g, n_prefill_between(a["ts"], b["ts"])))
        rows = {}
        for k in sorted(bins):
            v = bins[k]; am = statistics.mean(acc[k]) if acc[k] else None
            rows[f"bs{k[0]}/{k[1]}"] = {"n": len(v), "step_ms_median": statistics.median(v), "p10": percentile(v, .1),
                                         "p90": percentile(v, .9), "accept_len_mean": am,
                                         "ms_per_token_per_request": statistics.median(v) / am if am else None}
        # clean gaps (no prefill line anywhere) far above their bin's median: decode stalls with no
        # logged prefill cause (host stalls, compiles, collectives waiting on another rank)
        long_gaps = []
        for k, v in clean_at.items():
            m = statistics.median(bins[k])
            for t, g in v:
                if g / interval * 1e3 > long_factor * m:
                    long_gaps.append({"end_utc": dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%H:%M:%S.%f")[:-3],
                                      "gap_s": g, "excess_s": g - interval * m / 1e3, "bin": f"bs{k[0]}/{k[1]}"})
        long_gaps.sort(key=lambda x: x["end_utc"])
        # every clean gap of the rank pooled over its bins (the rank's overall decode round time)
        pool = [x for v in bins.values() for x in v]; pacc = [x for v in acc.values() for x in v]
        pam = statistics.mean(pacc) if pacc else None
        pooled = {"n": len(pool), "step_ms_median": statistics.median(pool) if pool else None,
                  "p10": percentile(pool, .1), "p90": percentile(pool, .9), "min": min(pool, default=None),
                  "max": max(pool, default=None), "accept_len_mean": pam,
                  "ms_per_token_per_request": statistics.median(pool) / pam if pool and pam else None}
        budget = max((e.get("new_token", 0) for e in L if e["kind"] == "Mix"), default=0)
        mix = collections.defaultdict(list); full = []
        for a, b in zip(L, L[1:]):
            if a["kind"] == "Mix" and b["kind"] == "Mix":
                ms = (b["ts"] - a["ts"]) * 1e3
                mix[(a.get("running", 0) - a.get("new_seq", 0), ctx_bucket(a.get("avg_seq_len", 0)))].append(ms)
                if a.get("new_token", 0) == budget:
                    full.append(ms)
        def summary(v):
            return {"n": len(v), "round_ms_median": statistics.median(v), "p10": percentile(v, .1),
                    "p90": percentile(v, .9)} if v else {"n": 0}
        mix_rounds = {"budget_tokens": budget, "bins": {f"d{k[0]}/{k[1]}": summary(mix[k]) for k in sorted(mix)},
                      "all": summary([x for v in mix.values() for x in v]), "full_budget": summary(full),
                      "upper_bound": interval > 1}
        no_clean = None
        if not pool:
            no_clean = ("no clean Decode-to-Decode gap: every gap holds a Prefill/Mix line of some rank (mixed rounds or "
                        "attention-DP prefill each round) or changes the running batch; read mix_rounds, or rerun with "
                        "--decode-log-interval 1 (amd-tracking: RECIPE_DECODE_LOG_INTERVAL=1)")
        out["ranks"][str(r)] = {"clean_steps": rows, "clean_all": pooled, "no_clean_reason": no_clean,
                                "mix_rounds": mix_rounds, "prefill_held_gaps": len(held_r), "post_prefill_gaps": post_prefill,
                                "long_clean_gaps": {"factor": long_factor, "n": len(long_gaps),
                                                    "excess_s": sum(x["excess_s"] for x in long_gaps), "gaps": long_gaps},
                                "prefill_rounds_with_decode_resident": {"n": pf_res_n, "tokens": pf_res_tok,
                                                                        "time_s": pf_res_s}}
        held += [(r,) + h for h in held_r]
    med = {k: statistics.median(v) for k, v in clean_all.items()}
    allmed = statistics.median([x for v in clean_all.values() for x in v]) if clean_all else None
    ex = 0.0
    for r, k, g, n in held:
        ex += max(g - interval * med.get(k, allmed or 0) / 1e3, 0.0)
    out["prefill_held"] = {"gaps": len(held), "excess_decode_time_s_summed_over_ranks": ex,
                           "time_s_summed_over_ranks": sum(g for _, _, g, _ in held)}
    return out


def _infx_percentile(values, p):
    """Linear interpolation between closest ranks, p in 0-100 (InferenceX infx/results/agentic/common.py
    percentile, which its AgentX interactivity uses)."""
    if not values:
        return None
    v = sorted(values); k = (len(v) - 1) * p / 100; f = int(k)
    return v[f] if f + 1 >= len(v) else v[f] + (k - f) * (v[f + 1] - v[f])


def _metric(rec, key):
    v = rec.get("metrics", {}).get(key)
    return v.get("value") if isinstance(v, dict) else v


def decode_context_quantiles(export, n, phase="profiling", points=64):
    """--decode-contexts: the context-length distribution of decode request-steps from an AIPerf profile_export.jsonl.

    Request i (a record of ``phase`` without error, OSL >= 2) is in decode at contexts ISL_i .. ISL_i + OSL_i; at a
    constant acceptance its decode request-steps are proportional to OSL_i and spread evenly over that range, so it
    contributes ``min(OSL_i, points)`` contexts ISL_i + (j + 0.5) OSL_i / m with weight OSL_i / m each. Returns the
    weighted mean, p10 / p50 / p90 / p99 / max, and ``n`` representative contexts: the weighted quantiles at
    (k + 0.5) / n, k = 0 .. n - 1 (a step of ``n`` decode requests drawn evenly from that distribution)."""
    recs = []
    with open(export) as fh:
        for line in fh:
            if not line.strip():
                continue
            x = json.loads(line)
            md = x.get("metadata", {})
            if x.get("error") or md.get("benchmark_phase", "profiling") != phase:
                continue
            osl, isl = _metric(x, "output_sequence_length"), _metric(x, "input_sequence_length")
            if osl and isl and osl >= 2:
                recs.append((isl, osl))
    if not recs:
        raise SystemExit(f"{export}: no {phase} request with OSL >= 2")
    pts = []
    for isl, osl in recs:
        m = min(int(osl), points)
        pts += [(isl + (j + 0.5) * osl / m, osl / m) for j in range(m)]
    pts.sort()
    total = sum(w for _, w in pts)
    mean = sum(c * w for c, w in pts) / total

    def quantiles(qs):
        out, acc, i = [], 0.0, 0
        for q in qs:
            while i < len(pts) - 1 and acc + pts[i][1] < q * total:
                acc += pts[i][1]
                i += 1
            out.append(pts[i][0])
        return out
    p10, p50, p90, p99 = quantiles([0.10, 0.50, 0.90, 0.99])
    reps = quantiles([(k + 0.5) / n for k in range(n)]) if n else []
    return {"export": export, "phase": phase, "requests": len(recs), "decode_tokens": sum(o for _, o in recs),
            "mean": mean, "p10": p10, "p50": p50, "p90": p90, "p99": p99, "max": pts[-1][0],
            "representative": [int(round(c)) for c in reps]}


def predict_intvty(st, export, rank=None, min_bin_n=3):
    """--predict-intvty: median and P90 interactivity (1 / percentile of per-request ITL, InferenceX's AgentX
    definition) predicted from a step table (step_table) and the AIPerf profile_export.jsonl's requests.

    Request i (a profiling record without error, InferenceX's load_records rule, OSL >= 2) decodes n_i = OSL_i - 1
    tokens in R_i = ceil(n_i / A) rounds, A = the rank's clean_all accept_len_mean (achieved tokens per round), so
    ITL_i = s_i R_i / n_i. "binned": s_i = the batch-1 median step of the request's context bucket (ISL + OSL/2;
    a bs1 bin with at least min_bin_n clean gaps, else clean_all); "flat": s_i = clean_all's median; "+overlap":
    s_i = (1 - f_i) s_bs1 + f_i s_bs2, f_i the fraction of the request's decode interval [start + TTFT, end] that
    another request (any phase, no error) was in flight, s_bs2 the bs2 bin of its bucket, else the median of the
    bs2 bins, else s_bs1 overall. Also the export's own ITL percentiles (full_response_inter_token_latency, else
    inter_token_latency), per agent depth (0 / subagent) the requests' median ITL and mean overlap, and the
    decode-token (OSL) share by context bucket."""
    ranks = st["ranks"]
    rank = str(rank) if rank is not None else ("0" if "0" in ranks else sorted(ranks)[0])
    r = ranks[rank]; allb = r["clean_all"]
    A = allb["accept_len_mean"]; step_ms = allb["step_ms_median"]
    if not A or not step_ms:  # checked before scaling: a rank without a clean gap has step_ms_median None
        raise SystemExit(f"{st['log']}: rank {rank} has no clean decode step or acceptance for --predict-intvty")
    step = step_ms / 1e3
    bins = {k.split("/", 1)[1]: v["step_ms_median"] / 1e3 for k, v in r["clean_steps"].items()
            if k.startswith("bs1/") and v["n"] >= min_bin_n}
    bins2 = {k.split("/", 1)[1]: v["step_ms_median"] / 1e3 for k, v in r["clean_steps"].items()
             if k.startswith("bs2/") and v["n"] >= min_bin_n}
    step2 = statistics.median(bins2.values()) if bins2 else step
    recs = [json.loads(line) for line in open(export) if line.strip()]
    ok = [x for x in recs if not x.get("error") and x.get("metadata", {}).get("request_start_ns") is not None
          and x["metadata"].get("request_end_ns") is not None]
    iv = [(x["metadata"]["request_start_ns"], x["metadata"]["request_end_ns"]) for x in ok]

    def overlap(x):
        md = x["metadata"]; s0, e0 = md["request_start_ns"], md["request_end_ns"]
        d0 = s0 + (_metric(x, "time_to_first_token") or 0) * 1e6
        segs = sorted((max(a, d0), min(c, e0)) for a, c in iv if (a, c) != (s0, e0) and a < e0 and c > d0)
        tot = 0; cur = None
        for a, c in segs:
            if cur and a <= cur[1]:
                cur = (cur[0], max(cur[1], c))
            else:
                if cur:
                    tot += cur[1] - cur[0]
                cur = (a, c)
        if cur:
            tot += cur[1] - cur[0]
        return tot / (e0 - d0) if e0 > d0 else 0.0

    pred, flat, ov, meas, dist, depth = [], [], [], [], {}, {}
    for x in ok:
        if x.get("metadata", {}).get("benchmark_phase", "profiling") != "profiling":
            continue
        osl, isl = _metric(x, "output_sequence_length"), _metric(x, "input_sequence_length")
        if not osl or osl < 2:
            continue
        n = osl - 1; b = ctx_bucket(isl + osl / 2)
        dist[b] = dist.get(b, 0) + osl
        s1 = bins.get(b, step); rounds = math.ceil(n / A); f = overlap(x)
        pred.append(s1 * rounds / n); flat.append(step * rounds / n)
        ov.append(((1 - f) * s1 + f * bins2.get(b, step2)) * rounds / n)
        v = _metric(x, "full_response_inter_token_latency") or _metric(x, "inter_token_latency")
        if v:
            meas.append(v / 1e3)
            depth.setdefault(str(int(bool(x["metadata"].get("agent_depth")))), []).append((v, f))
    inv = lambda vals, p: (1 / q if (q := _infx_percentile(vals, p)) else None)  # noqa: E731
    total = sum(dist.values())
    return {"rank": rank, "export": export, "accept_len": A, "step_ms": step * 1e3, "step_bs2_ms": step2 * 1e3,
            "bs1_bins_ms": {k: v * 1e3 for k, v in bins.items()}, "bs2_bins_ms": {k: v * 1e3 for k, v in bins2.items()},
            "a_over_step": A / step, "n_requests": len(pred),
            "pred_median": inv(pred, 50), "pred_p90": inv(pred, 90),
            "pred_flat_median": inv(flat, 50), "pred_flat_p90": inv(flat, 90),
            "pred_overlap_median": inv(ov, 50), "pred_overlap_p90": inv(ov, 90),
            "export_median": inv(meas, 50), "export_p90": inv(meas, 90),
            "by_agent_depth": {k: {"n": len(v), "median_itl_ms": statistics.median(a for a, _ in v),
                                   "mean_overlap": statistics.mean(f for _, f in v)} for k, v in sorted(depth.items())},
            "decode_tokens_by_context": {k: {"tokens": dist[k], "share": dist[k] / total}
                                         for k in sorted(dist, key=lambda k: (k == "other", int(k.split("k")[0]) if k != "other" else 0))}}


def predict_intvty_markdown(rows):
    """Three tables for --predict-intvty rows [(label, predict_intvty result)]: predictions against the export's
    own percentiles, agent depth, and the decode-token share by context."""
    pct = lambda a, b: f"{100 * (a - b) / b:+.1f}%" if a and b else "-"  # noqa: E731
    f1 = lambda v: fmt(v, ".1f")  # noqa: E731
    out = ["| run | A (tok/round) | step bs1 ms | step bs2 ms | A/step | pred median (binned) | pred P90 (binned) | "
           "pred median (+overlap) | pred P90 (+overlap) | export median | export P90 | median err (+overlap) | "
           "P90 err (+overlap) | P90 err (flat A/step) |", "|" + "---|" * 14]
    for label, x in rows:
        out.append(f"| {label} | {x['accept_len']:.3f} | {x['step_ms']:.2f} | {x['step_bs2_ms']:.2f} | {x['a_over_step']:.1f} | "
                   f"{f1(x['pred_median'])} | {f1(x['pred_p90'])} | {f1(x['pred_overlap_median'])} | {f1(x['pred_overlap_p90'])} | "
                   f"{f1(x['export_median'])} | {f1(x['export_p90'])} | {pct(x['pred_overlap_median'], x['export_median'])} | "
                   f"{pct(x['pred_overlap_p90'], x['export_p90'])} | {pct(x['a_over_step'], x['export_p90'])} |")
    out += ["", "| run | depth-0 requests: n, median ITL ms, mean decode overlap | subagent requests: n, median ITL ms, mean decode overlap |",
            "|---|---|---|"]
    for label, x in rows:
        cell = lambda d: f"{d['n']}, {d['median_itl_ms']:.3f}, {d['mean_overlap']:.2f}" if d else "-"  # noqa: E731
        out.append(f"| {label} | {cell(x['by_agent_depth'].get('0'))} | {cell(x['by_agent_depth'].get('1'))} |")
    buckets = sorted({b for _, x in rows for b in x["decode_tokens_by_context"]},
                     key=lambda k: (k == "other", int(k.split("k")[0]) if k != "other" else 0))
    out += ["", "| context (ISL + OSL/2) | " + " | ".join(label for label, _ in rows) + " |", "|---|" + "---|" * len(rows)]
    for b in buckets:
        out.append(f"| {b} | " + " | ".join(f"{100 * x['decode_tokens_by_context'][b]['share']:.1f}%"
                                            if b in x["decode_tokens_by_context"] else "-" for _, x in rows) + " |")
    return "\n".join(out) + "\n"


def step_markdown(st):
    lines = ["| rank | bin (running batch / context) | n gaps | step ms median [p10, p90] | accept/step | ms per token per request |",
             "|---|---|---|---|---|---|"]
    for r, x in st["ranks"].items():
        steps = dict(x["clean_steps"])
        if len(steps) > 1 and x.get("clean_all", {}).get("n"):
            steps["all"] = x["clean_all"]
        for k, v in steps.items():
            a = v["accept_len_mean"]; t = v["ms_per_token_per_request"]
            lines.append(f"| {r} | {k} | {v['n']} | {v['step_ms_median']:.2f} [{v['p10']:.2f}, {v['p90']:.2f}] | "
                         f"{a:.2f} | {t:.2f} |" if a else f"| {r} | {k} | {v['n']} | {v['step_ms_median']:.2f} | - | - |")
        if x.get("no_clean_reason"):
            lines.append(f"| {r} | none | 0 | {x['no_clean_reason']} | - | - |")
    mixed = [(r, x["mix_rounds"]) for r, x in st["ranks"].items() if x.get("mix_rounds", {}).get("all", {}).get("n")]
    if mixed:
        lines += ["", "| rank | Mix rounds (decode rows / context) | n | round ms median [p10, p90] |", "|---|---|---|---|"]
        for r, m in mixed:
            bound = " (upper bound: decode-log-interval > 1)" if m["upper_bound"] else ""
            for k, v in [*m["bins"].items(), ("all" + bound, m["all"]),
                         (f"full budget ({m['budget_tokens']} tokens)", m["full_budget"])]:
                if v["n"]:
                    lines.append(f"| {r} | {k} | {v['n']} | {v['round_ms_median']:.2f} [{v['p10']:.2f}, {v['p90']:.2f}] |")
    return "\n".join(lines) + "\n"


def evalscope(d):
    for root, _, names in os.walk(d):
        if "benchmark_summary.json" in names:
            p = os.path.join(root, "benchmark_summary.json")
            j = json.load(open(p)); j["_path"] = p; j["_sha256"] = sha256(p)
            return j
    return None


def phase_windows(benchmark_json):
    """(label, output_dir, start, end) epoch windows of an amd-tracking EvalScope matrix run, from
    each result's started_at/finished_at; the label is the phase, PHASE-cC for a phase the matrix repeats
    across concurrencies (measured-1 at c1, c2, ...)."""
    bj = json.load(open(benchmark_json))
    missing = [r.get("phase") for r in bj["results"] if "started_at" not in r or "finished_at" not in r]
    if missing:
        raise SystemExit(f"{benchmark_json}: phases {missing} have no started_at/finished_at "
                         "(recorded by amd-tracking's run_evalscope_matrix.py)")
    labels = phase_labels(bj["results"])
    dup = [k for k, n in collections.Counter(labels).items() if n > 1]
    if dup:
        raise SystemExit(f"{benchmark_json}: results {dup} share a phase and concurrency")
    return [(n, r["output_dir"], parse_iso(r["started_at"]), parse_iso(r["finished_at"]))
            for n, r in zip(labels, bj["results"])]


def phase_labels(results):
    """The label of each matrix result: PHASE-cC for a phase with one result per concurrency (a matrix ladder,
    so the slices of one phase do not overwrite each other), else PHASE. Runs of this tool carry it as "label"."""
    count = collections.Counter(r["phase"] for r in results)
    return [f"{r['phase']}-c{int(r['concurrency'])}" if count[r["phase"]] > 1 and "concurrency" in r else r["phase"]
            for r in results]


def write_slices(logs, windows, out_dir):
    """Write the lines of the server logs that fall in each window to out_dir/LABEL.log."""
    os.makedirs(out_dir, exist_ok=True)
    lines = []
    for log in logs:
        for raw in open(log, errors="replace"):
            t = parse_ts(raw)[0]
            if t is not None:
                lines.append((t, raw if raw.endswith("\n") else raw + "\n"))
    lines.sort(key=lambda x: x[0])
    paths = []
    for phase, _, a, b in windows:
        path = os.path.join(out_dir, f"{phase}.log")
        with open(path, "w") as fh:
            fh.writelines(text for t, text in lines if a <= t and (b is None or t < b))
        paths.append(path)
    return paths


def markdown(runs, log_interval=None):
    head = ("| run | span s | requests per rank | busiest rank prefill s = chunks x median ms (share) | decode s (share) "
            "| Decode-line batch | full-batch round ms | acceptance (lines; RequestStats) | idle s | prefill->decode "
            "boundaries |")
    lines = [head, "|" + "---|" * 10]
    for r in runs:
        R = r["ranks"]
        k, b = busiest_rank(R)
        span = r["server_span_s"]
        g = b["full_batch_line_gap_s"]["median"]
        rnd = f"{g / log_interval * 1e3:.1f}" if g and log_interval else "-"
        acc = [R[q]["avg_accept_len_line_mean"] for q in sorted(R)]
        rs = (r.get("requeststats") or {}).get("acc_len_mean")
        acc_text = ", ".join("-" if x is None else f"{x:.2f}" for x in acc) + ("" if rs is None else f"; {rs:.2f}")
        nreq = [R[q]["requests_by_prefill_tokens"] for q in sorted(R)]
        split = "/".join("-" if x is None else f"{x:g}" for x in nreq)
        lines.append(
            f"| {r['label']} | {span:.2f} | {split} | "
            f"{b['prefill_time_s']:.2f} = {b['prefill_chunks']} x {b['chunk_time_s']['median'] * 1e3:.1f} "
            f"({b['prefill_time_s'] / span * 100:.1f}%) | {b['decode_time_s']:.2f} ({b['decode_time_s'] / span * 100:.1f}%) | "
            f"{b['full_batch']} | {rnd} | {acc_text} | {b['idle_s']:.2f} | {b['prefill_to_decode_boundaries']} |")
    return "\n".join(lines) + "\n"


def prefill_rate(path, prompt_tokens, batch):
    """Median prefill tok/s at concurrency `batch` from a run_evalscope_matrix.py --prefill-summary
    benchmark.json whose prompt_tokens is `prompt_tokens`."""
    bj = json.load(open(path))
    if "prefill_summary" not in bj:
        raise SystemExit(f"{path}: no prefill_summary (run run_evalscope_matrix.py with --prefill-summary)")
    if bj.get("prompt_tokens") != prompt_tokens:
        raise SystemExit(f"{path}: prompt_tokens {bj.get('prompt_tokens')} != {prompt_tokens}")
    for r in bj["prefill_summary"]:
        if int(r["concurrency"]) == batch:
            rate = (r.get("prefill_tok_per_s") or {}).get("median")
            if rate is None:
                raise SystemExit(f"{path}: concurrency {batch} has no prefill_tok_per_s median")
            return float(rate)
    raise SystemExit(f"{path}: no prefill_summary row of concurrency {batch}")


def tpot_ms(value):
    """MS as a number, or CSV@POINT: decode_tpot_ms_median of row POINT of a report_retained_kv.py
    --repetitions-only table."""
    path, sep, point = value.rpartition("@")
    if not sep:
        return float(value)
    for r in csv.DictReader(open(path)):
        if r["point"] == point:
            if not r.get("decode_tpot_ms_median"):
                raise SystemExit(f"{path}: point {point} has no decode_tpot_ms_median")
            return float(r["decode_tpot_ms_median"])
    raise SystemExit(f"{path}: no point {point}")


def run_terms(runs, interval, steps):
    """Medians over runs of the busiest rank's prefill, decode and idle time and Decode-line step."""
    if any(not r["ranks"] for r in runs):
        raise SystemExit("a run has no ranks")
    b = [busiest_rank(r["ranks"])[1] for r in runs]
    if any(x["decode_line_interval_median_s"] is None for x in b):
        raise SystemExit("a run's busiest rank has no consecutive Decode lines")
    accs = [(r.get("requeststats") or {}).get("acc_len_mean") for r in runs]
    t = {"span": statistics.median(r["server_span_s"] for r in runs),
         "prefill": statistics.median(x["prefill_time_s"] for x in b),
         "decode": statistics.median(x["decode_time_s"] for x in b),
         "idle": statistics.median(x["idle_s"] for x in b),
         "step_ms": statistics.median(x["decode_line_interval_median_s"] / interval * 1e3 for x in b),
         "acceptance": statistics.median(accs) if all(accs) else None}
    t["tail"] = t["decode"] - steps / (t["acceptance"] or 1) * t["step_ms"] / 1e3
    return t


def predict(runs, prefill, tpots, acceptance, requests, prompt_tokens, output_tokens, concurrency,
            interval):
    """Prediction rows and what-ifs (see the module docstring); returns a JSON-able dict."""
    if requests % concurrency:
        raise SystemExit(f"--requests {requests} is not a whole number of waves of {concurrency}")
    steps = requests // concurrency * (output_tokens - 1)
    work = requests * prompt_tokens
    rate = {name: prefill_rate(path, prompt_tokens, concurrency) for name, path in prefill.items()}
    terms = {cfg: run_terms(rs, interval, steps) for cfg, rs in runs.items()}
    preds = []
    for name, cfg, ms in tpots:
        if cfg not in rate:
            raise SystemExit(f"--tpot {name}: no --prefill table named {cfg}")
        pre, dec = work / rate[cfg], steps * ms / 1e3
        preds.append({"name": name, "config": cfg, "prefill_s": pre, "prefill_tok_s": rate[cfg],
                      "decode_s": dec, "span_s": pre + dec, "req_s": requests / (pre + dec),
                      "residuals_s": [r["server_span_s"] - pre - dec for r in runs.get(cfg, [])]})
    whatif = []
    for x, t in terms.items():
        whatif.append((f"{x} as measured (model check)", t["prefill"] + t["decode"] + t["idle"]))
    for x, t in terms.items():
        for y, u in terms.items():
            if x != y:
                whatif.append((f"{x} with {y}'s end-to-end prefill time", u["prefill"] + t["decode"] + t["idle"]))
                whatif.append((f"{x} with {y}'s end-to-end decode time", t["prefill"] + u["decode"] + t["idle"]))
        for name, r in rate.items():
            if name != x:
                whatif.append((f"{x} with {name}'s prefill-ladder rate", work / r + t["decode"] + t["idle"]))
    for name, cfg, ms in tpots:
        if cfg in terms:
            t = terms[cfg]
            whatif.append((f"{cfg}, decode at {name} ({ms:g} ms per output token)",
                           t["prefill"] + steps * ms / 1e3 + t["tail"] + t["idle"]))
    for cfg, a in acceptance.items():
        if cfg not in terms:
            raise SystemExit(f"--acceptance {cfg}: no --runs named {cfg}")
        t = terms[cfg]
        whatif.append((f"{cfg}, acceptance {a:g} at the measured step time",
                       t["prefill"] + steps / a * t["step_ms"] / 1e3 + t["tail"] + t["idle"]))
    return {"workload": {"requests": requests, "prompt_tokens": prompt_tokens, "output_tokens": output_tokens,
                         "concurrency": concurrency, "decode_steps": steps},
            "terms": terms, "predictions": preds,
            "whatif": [{"name": n, "span_s": v, "req_s": requests / v} for n, v in whatif]}


def predict_markdown(res):
    lines = ["| prediction | prefill term s | decode term s | predicted span s / req/s | residuals (measured - predicted) s |",
             "|---|---|---|---|---|"]
    for p in res["predictions"]:
        lines.append(f"| {p['name']} | {p['prefill_s']:.2f} ({p['prefill_tok_s']:.0f} tok/s) | {p['decode_s']:.2f} | "
                     f"{p['span_s']:.1f} / {p['req_s']:.3f} | {' / '.join(f'{x:+.1f}' for x in p['residuals_s'])} |")
    lines += ["", "| what-if (ESTIMATE) | span s | req/s |", "|---|---|---|"]
    lines += [f"| {w['name']} | {w['span_s']:.2f} | {w['req_s']:.3f} |" for w in res["whatif"]]
    return "\n".join(lines) + "\n"



def _repetition(phase, prefix):
    """Repetition index of a measured phase: 'measured' (one repetition) -> 1, 'measured-N' -> N."""
    rest = str(phase)[len(prefix):]
    if rest == "":
        return 1
    if rest.startswith("-") and rest[1:].isdigit():
        return int(rest[1:])
    return None


def _range(values):
    v = [x for x in values if x is not None]
    return {"median": statistics.median(v), "min": min(v), "max": max(v), "n": len(v)} if v else None


def harmonic_mean(values):
    """1 / mean(1/v): the acceptance whose step count matches a set of requests' (each decodes in D / A_i steps)."""
    return len(values) / sum(1 / v for v in values)


def accept_points(label, bench, decomp, interval, server_log=None, requests=None, concurrencies=None):
    """Per (phase, concurrency) point of one run: tok/s, TTFT, TPOT, the decode step (s) from this tool's
    decomposition JSON and the acceptance: the harmonic mean of per-request values, the server's when every
    request matched a server line, else EvalScope's per-request values, else None (acceptance_source None)."""
    bj = json.load(open(bench))
    steps = {}
    for row in point_table([decomp], interval) if decomp else []:
        steps[row["label"]] = row["decode_round_s_upper_median"]
    server = acceptance_by_rid(server_log) if server_log else {}
    per_req = collections.defaultdict(list)
    for path in requests or []:
        for line in open(path):
            if line.strip():
                x = json.loads(line)
                per_req[(x["phase"], int(x["concurrency"]))].append(x)
    out = {}
    for r, name in zip(bj["results"], phase_labels(bj["results"])):
        c = int(r["concurrency"])
        if concurrencies and c not in concurrencies:
            continue
        s = r["summary"]
        point = {"label": label, "phase": r["phase"], "concurrency": c,
                 "output_tokens": float(s["Avg Output Tokens"]),
                 "tok_per_s": float(s["Output Throughput (tok/s)"]), "ttft_ms": float(s["Avg TTFT (ms)"]),
                 "tpot_ms": float(s["Avg TPOT (ms)"]), "latency_ms": float(s["Avg Latency (s)"]) * 1e3,
                 "acceptance": None, "acceptance_source": None,
                 "acceptance_evalscope_summary": s.get("Avg Decoded Tok/Iter"),
                 "step_ms": None if steps.get(name) is None else steps[name] * 1e3}
        reqs = per_req.get((r["phase"], c), [])
        acc = [x["acc_len"] for x in reqs if x.get("acc_len") is not None]
        srv = [server[x["request_id"]] for x in reqs if x.get("request_id") in server]
        if reqs:
            point["acceptance_requests"] = acc
            point["acceptance_requests_mean"] = statistics.mean(acc) if acc else None
        if reqs and server:
            point["acceptance_server"] = srv
            point["acceptance_server_mean"] = statistics.mean(srv) if srv else None
            point["server_matched_requests"] = len(srv)
            diffs = [abs(x["acc_len"] - server[x["request_id"]]) for x in reqs
                     if x.get("acc_len") is not None and x.get("request_id") in server]
            point["acceptance_evalscope_vs_server_max_abs_diff"] = max(diffs) if diffs else None
        # The server counts verify steps; EvalScope counts stream chunks, and one chunk can carry more than
        # one step's tokens, so the server's values (when every request matched) are the ones used.
        if reqs and len(srv) == len(reqs):
            point["acceptance"], point["acceptance_source"] = harmonic_mean(srv), "server"
        elif reqs and len(acc) == len(reqs):
            point["acceptance"], point["acceptance_source"] = harmonic_mean(acc), "evalscope requests"
        if point["acceptance"] is not None and point["step_ms"]:
            point["implied_tpot_ms"] = point["step_ms"] / point["acceptance"]
        out[(r["phase"], c)] = point
    return out


def accept_split(specs, decomps, interval, server_logs=None, requests=None, concurrencies=None,
                 phase_prefix="measured"):
    if len(specs) < 2:
        raise SystemExit("--accept-split needs REF=BENCHMARK_JSON and at least one more LABEL=BENCHMARK_JSON")
    server_logs, requests, decomps = server_logs or {}, requests or {}, decomps or {}
    missing = [l for l, _ in specs if l not in decomps]
    if decomps and missing:
        raise SystemExit(f"--accept-split: no --accept-decompose for {missing}")
    prompts = {json.load(open(p)).get("prompt_tokens") for _, p in specs} - {None}
    if len(prompts) > 1:
        raise SystemExit(f"--accept-split: prompt lengths differ ({sorted(prompts)})")
    points = {l: accept_points(l, p, decomps.get(l), interval, server_logs.get(l), requests.get(l), concurrencies)
              for l, p in specs}
    ref = specs[0][0]
    res = {"reference": ref, "decode_log_interval": interval,
           "inputs": {l: {"benchmark_json": p, "sha256": sha256(p), "decompose_json": decomps.get(l),
                          "server_logs": server_logs.get(l), "requests": requests.get(l)} for l, p in specs},
           "points": [pt for l, _ in specs for pt in points[l].values()], "pairs": [], "summary": []}
    for label, _ in specs[1:]:
        for key, x in points[label].items():
            r = points[ref].get(key)
            if r is None:
                continue
            pair = {"label": label, "reference": ref, "phase": key[0], "concurrency": key[1]}
            d = x["output_tokens"] - 1
            pair["tok_per_s_ratio"] = x["tok_per_s"] / r["tok_per_s"]
            pair["log_tok_per_s_ratio"] = math.log(pair["tok_per_s_ratio"])
            pair["latency_gap_ms"] = ((x["ttft_ms"] + d * x["tpot_ms"])
                                      - (r["ttft_ms"] + (r["output_tokens"] - 1) * r["tpot_ms"]))
            pair["ttft_part_ms"] = x["ttft_ms"] - r["ttft_ms"]
            if x["output_tokens"] != r["output_tokens"]:
                pair["split_incomplete"] = f"output lengths differ: {x['output_tokens']:g} vs {r['output_tokens']:g}"
                res["pairs"].append(pair)
                continue
            pair["decode_part_ms"] = d * (x["tpot_ms"] - r["tpot_ms"])
            if not decomps:
                pair["split_incomplete"] = "no --accept-decompose (TTFT and decode parts only)"
            elif x["acceptance_source"] != r["acceptance_source"]:
                pair["split_incomplete"] = (f"acceptance sources differ: {x['acceptance_source']} vs "
                                            f"{r['acceptance_source']}")
            elif x["acceptance_source"] is None:
                pair["split_incomplete"] = "no per-request acceptance (--accept-requests)"
            elif not (x["step_ms"] and r["step_ms"]):
                pair["split_incomplete"] = "no decode step in the decomposition"
            else:
                ax, ar, sx, sr = x["acceptance"], r["acceptance"], x["step_ms"], r["step_ms"]
                pair["acceptance_source"] = x["acceptance_source"]
                pair.update(acceptance_ratio=ax / ar, step_ratio=sx / sr,
                            log_accept=math.log(ax / ar), log_step=-math.log(sx / sr),
                            step_part_ms=d * (sx - sr) / ar, accept_part_ms=d * sx * (1 / ax - 1 / ar),
                            other_part_ms=d * ((x["tpot_ms"] - sx / ax) - (r["tpot_ms"] - sr / ar)))
                g = pair["latency_gap_ms"]
                for k in ("ttft", "step", "accept", "other"):
                    pair[f"{k}_share"] = pair[f"{k}_part_ms"] / g if g else None
            res["pairs"].append(pair)
        cs = sorted({p["concurrency"] for p in res["pairs"] if p["label"] == label})
        for c in cs:
            meas = [p for p in res["pairs"] if p["label"] == label and p["concurrency"] == c
                    and str(p["phase"]).startswith(phase_prefix)]
            row = {"label": label, "reference": ref, "concurrency": c, "repetitions": len(meas),
                   "split_incomplete": sum("split_incomplete" in p for p in meas)}
            for k in ("tok_per_s_ratio", "acceptance_ratio", "step_ratio", "latency_gap_ms", "ttft_part_ms",
                      "decode_part_ms", "step_part_ms", "accept_part_ms", "other_part_ms", "ttft_share", "step_share",
                      "accept_share", "other_share", "log_tok_per_s_ratio", "log_accept", "log_step"):
                row[k] = _range([p.get(k) for p in meas])
            res["summary"].append(row)
    # per label and concurrency: median [min, max] of each measured point's own values (the reference included)
    res["point_summary"] = []
    for label, _ in specs:
        for c in sorted({k[1] for k in points[label]}):
            meas = [p for k, p in points[label].items() if k[1] == c and str(k[0]).startswith(phase_prefix)]
            row = {"label": label, "concurrency": c, "repetitions": len(meas),
                   "acceptance_source": sorted({str(p["acceptance_source"]) for p in meas})}
            for k in ("tok_per_s", "ttft_ms", "tpot_ms", "acceptance", "acceptance_evalscope_summary", "step_ms",
                      "implied_tpot_ms"):
                row[k] = _range([p.get(k) for p in meas])
            res["point_summary"].append(row)
    return res


def accept_split_markdown(res):
    f = lambda v, spec: "-" if v is None else format(v, spec)
    out = ["| config | phase | C | tok/s | TTFT ms | TPOT ms | acceptance used (harmonic; source) | per-request EvalScope mean "
           "| server mean (matched) | max abs diff | decode step ms | step/A ms |", "|" + "---|" * 12]
    for p in res["points"]:
        out.append(f"| {p['label']} | {p['phase']} | {p['concurrency']} | {p['tok_per_s']:.1f} | {p['ttft_ms']:.1f} | "
                   f"{p['tpot_ms']:.2f} | {f(p['acceptance'], '.3f')} ({p['acceptance_source'] or '-'}) | "
                   f"{f(p.get('acceptance_requests_mean'), '.3f')} | "
                   f"{f(p.get('acceptance_server_mean'), '.3f')} ({p.get('server_matched_requests', '-')}) | "
                   f"{f(p.get('acceptance_evalscope_vs_server_max_abs_diff'), '.3f')} | {f(p['step_ms'], '.2f')} | "
                   f"{f(p.get('implied_tpot_ms'), '.2f')} |")
    out += ["", "| config vs ref | phase | C | tok/s ratio | A ratio | step ratio | latency gap ms | TTFT part | decode part "
            "| step part | acceptance part | other part | acceptance share |", "|" + "---|" * 13]
    for p in res["pairs"]:
        out.append(f"| {p['label']} vs {p['reference']} | {p['phase']} | {p['concurrency']} | {p['tok_per_s_ratio']:.3f} | "
                   f"{f(p.get('acceptance_ratio'), '.3f')} | {f(p.get('step_ratio'), '.3f')} | {p['latency_gap_ms']:.1f} | "
                   f"{p['ttft_part_ms']:.1f} | {f(p.get('decode_part_ms'), '.1f')} | {f(p.get('step_part_ms'), '.1f')} | "
                   f"{f(p.get('accept_part_ms'), '.1f')} | "
                   f"{f(p.get('other_part_ms'), '.1f')} | {f(p.get('accept_share'), '.2f')} |")
    rng = lambda x, spec: "-" if not x else f"{format(x['median'], spec)} [{format(x['min'], spec)}, {format(x['max'], spec)}]"
    out += ["", "| config vs ref | C | reps | tok/s ratio | A ratio | step ratio | latency gap ms | TTFT part ms "
            "| decode part ms | step part ms | acceptance part ms | other part ms | acceptance share | step share "
            "| TTFT share |", "|" + "---|" * 15]
    for r in res["summary"]:
        out.append(f"| {r['label']} vs {r['reference']} | {r['concurrency']} | {r['repetitions']} | "
                   f"{rng(r['tok_per_s_ratio'], '.3f')} | {rng(r['acceptance_ratio'], '.3f')} | {rng(r['step_ratio'], '.3f')} | "
                   f"{rng(r['latency_gap_ms'], '.0f')} | {rng(r['ttft_part_ms'], '.0f')} | {rng(r['decode_part_ms'], '.0f')} | "
                   f"{rng(r['step_part_ms'], '.0f')} | "
                   f"{rng(r['accept_part_ms'], '.0f')} | {rng(r['other_part_ms'], '.0f')} | {rng(r['accept_share'], '.2f')} | "
                   f"{rng(r['step_share'], '.2f')} | {rng(r['ttft_share'], '.2f')} |")
    out += ["", "| config | C | reps | tok/s | TTFT ms | TPOT ms | acceptance used (harmonic) | EvalScope Avg Decoded Tok/Iter (stream chunks, not acceptance) | decode step ms "
            "| step/A ms |", "|" + "---|" * 10]
    for r in res.get("point_summary", []):
        out.append(f"| {r['label']} | {r['concurrency']} | {r['repetitions']} | {rng(r['tok_per_s'], '.1f')} | "
                   f"{rng(r['ttft_ms'], '.0f')} | {rng(r['tpot_ms'], '.2f')} | {rng(r['acceptance'], '.2f')} | "
                   f"{rng(r['acceptance_evalscope_summary'], '.2f')} | {rng(r['step_ms'], '.2f')} | {rng(r['implied_tpot_ms'], '.2f')} |")
    return "\n".join(out) + "\n"


def measured_runs(paths):
    """this tool's JSON runs of the measured phases (label measured, measured-N or measured-N-cC)."""
    out = []
    for path in paths:
        out += [r for r in json.load(open(path)) if str(r.get("label", "")).startswith("measured")]
    if not out:
        raise SystemExit(f"{paths}: no measured runs")
    return out


def run_concurrency(r):
    """C from a PHASE-cC label, else None."""
    head, sep, c = str(r.get("label", "")).rpartition("-c")
    return int(c) if sep and c.isdigit() else None


def fit_chunk_line(runs):
    """(a_s, b_s_per_token, points {size: median s}) of t = a + b x over the runs' busiest ranks."""
    bysize = collections.defaultdict(list)
    for r in runs:
        for k, v in busiest_rank(r["ranks"])[1]["chunk_time_by_size_median_s"].items():
            bysize[int(k)].append(v)
    pts = {k: statistics.median(v) for k, v in sorted(bysize.items())}
    if len(pts) < 2:
        return None, None, pts  # one chunk size: no line (the runs can still give decode steps)
    xs, ys = list(pts), list(pts.values())
    mx, my = statistics.mean(xs), statistics.mean(ys)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return my - b * mx, b, pts


def run_repetition(r):
    """Repetition index N of a measured run label measured, measured-N or measured-N-cC (measured -> 1)."""
    head, sep, c = str(r.get("label", "")).rpartition("-c")
    phase = head if sep and c.isdigit() else str(r.get("label", ""))
    return _repetition(phase, "measured")


def fit_chunk_line_spread(runs):
    """Spread of the line over repetitions: per chunk size, the median over each repetition's runs of the busiest
    rank's chunk time (one value per repetition index N, the runs of every input file at N together); the line
    is fitted through every combination of one per-repetition value per size (the envelope of what the
    repetitions allow). Returns None for fewer than two sizes, else {points_ms_range, per_repetition_points_ms,
    a_ms_range, b_us_per_token_range, fixed_share_range, fixed_share_at} where fixed_share = a / t(x) at the
    largest fitted size x."""
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in runs:
        n = run_repetition(r)
        for k, v in busiest_rank(r["ranks"])[1]["chunk_time_by_size_median_s"].items():
            by[int(k)][n].append(v)
    if len(by) < 2:
        return None
    reps = {k: {n: statistics.median(v) for n, v in sorted(d.items())} for k, d in sorted(by.items())}
    xs, top = list(reps), max(reps)
    mx = statistics.mean(xs)
    sxx = sum((x - mx) ** 2 for x in xs)
    lines = []
    for ys in itertools.product(*(list(reps[x].values()) for x in xs)):
        my = statistics.mean(ys)
        b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
        a = my - b * mx
        lines.append((a, b, a / (a + b * top)))
    rng = lambda vals: [min(vals), max(vals)]  # noqa: E731
    return {"per_repetition_points_ms": {x: {n: v * 1e3 for n, v in d.items()} for x, d in reps.items()},
            "points_ms_range": {x: rng([v * 1e3 for v in d.values()]) for x, d in reps.items()},
            "a_ms_range": rng([l[0] * 1e3 for l in lines]), "b_us_per_token_range": rng([l[1] * 1e6 for l in lines]),
            "fixed_share_range": rng([l[2] for l in lines]), "fixed_share_at": top, "combinations": len(lines)}


def decode_steps(runs, interval):
    """{C: (step_s, acceptance)}: medians over the runs at C of the busiest rank's full-batch line gap / interval
    and line-mean acceptance."""
    by = collections.defaultdict(list)
    for r in runs:
        c, x = run_concurrency(r), busiest_rank(r["ranks"])[1]
        if c is not None and x["full_batch_line_gap_s"]["median"] and x["full_batch_accept_len_line_mean"]:
            by[c].append((x["full_batch_line_gap_s"]["median"] / interval, x["full_batch_accept_len_line_mean"]))
    return {c: (statistics.median(v[0] for v in vals), statistics.median(v[1] for v in vals)) for c, vals in by.items()}


def chunk_wave(a, b, chunk, groups, c, tokens):
    """(prefill_end_s, ttft_own_mean_s) of C prompts of TOKENS spread round-robin over GROUPS groups."""
    t = lambda x: a + b * x  # noqa: E731
    ends, own = [], []
    for g in range(groups):
        n = len(range(g, c, groups))
        if not n:
            continue
        total = n * tokens
        full, rem = divmod(total, chunk)
        ends.append(full * t(chunk) + (t(rem) if rem else 0.0))
        for i in range(1, n + 1):
            k = -(-i * tokens // chunk)  # 1-based index of the chunk holding the prompt's last token
            own.append(ends[-1] if k > full else k * t(chunk))
    return max(ends), statistics.mean(own)


def chunk_model(fits, lines, scenarios, concurrencies, tokens, output_tokens, interval):
    models, steps = {}, {}
    for name, paths in fits:
        runs = measured_runs(paths.split(","))
        a, b, pts = fit_chunk_line(runs)
        if a is not None:
            top = max(pts)
            models[name] = {"a_ms": a * 1e3, "b_us_per_token": b * 1e6, "source": "fit",
                            "points_ms": {k: v * 1e3 for k, v in pts.items()},
                            "fixed_share": a / (a + b * top), "fixed_share_at": top,
                            "spread": fit_chunk_line_spread(runs)}
        else:  # one chunk size: reported, usable as DECODE only
            models.setdefault("_points", {})[name] = {k: v * 1e3 for k, v in pts.items()}
        if interval:
            steps[name] = decode_steps(runs, interval)
    for name, spec in lines:
        am, sep, bu = spec.partition(":")
        if not sep:
            raise SystemExit(f"--chunk-line {name}={spec!r}: expected NAME=A_MS:B_US")
        models[name] = {"a_ms": float(am), "b_us_per_token": float(bu), "source": "stated"}
    rows = []
    for name, spec in scenarios:
        parts = spec.split(":")
        if len(parts) not in (3, 4) or parts[0] not in models or parts[0] == "_points":
            raise SystemExit(f"--chunk-scenario {name}={spec!r}: expected NAME=LINE:CHUNK:GROUPS[:DECODE], LINE one of {sorted(models)}")
        m = models[parts[0]]
        chunk, groups = int(parts[1]), int(parts[2])
        dec = parts[3] if len(parts) == 4 else None
        if dec is not None and dec not in steps:
            raise SystemExit(f"--chunk-scenario {name}: DECODE {dec!r} needs a --chunk-fit of that name and --decode-log-interval")
        for c in concurrencies:
            end, own = chunk_wave(m["a_ms"] / 1e3, m["b_us_per_token"] / 1e6, chunk, groups, c, tokens)
            row = {"scenario": name, "line": parts[0], "chunk": chunk, "groups": groups, "concurrency": c,
                   "prefill_end_s": end, "ttft_own_mean_s": own}
            if dec is not None and c in steps[dec]:
                step, acc = steps[dec][c]
                row.update(decode_step_ms=step * 1e3, acceptance=acc, decode_s=(output_tokens - 1) / acc * step)
                row["tok_per_s"] = c * output_tokens / (end + row["decode_s"])
            rows.append(row)
    base = {r["concurrency"]: r for r in rows if r["scenario"] == scenarios[0][0]}
    for r in rows:
        b0 = base.get(r["concurrency"])
        if b0 and r.get("tok_per_s") and b0.get("tok_per_s"):
            r["tok_per_s_ratio_to_first"] = r["tok_per_s"] / b0["tok_per_s"]
    return {"models": models, "rows": rows, "prompt_tokens": tokens, "output_tokens": output_tokens}


def chunk_model_markdown(res):
    out = ["| line | a ms | b us/token | source | points ms | a ms [min, max] | b us/token [min, max] | fixed share a/t(x) at x [min, max] |",
           "|---|---|---|---|---|---|---|---|"]
    for k, m in res["models"].items():
        if k == "_points":
            out += [f"| {n} | - | - | one chunk size | " + " ".join(f"{s}:{v:.1f}" for s, v in p.items()) + " | - | - | - |"
                    for n, p in m.items()]
            continue
        sp = m.get("spread")
        pts = " ".join(f"{s}:{v:.1f}" + (" [{:.1f}, {:.1f}]".format(*sp["points_ms_range"][s]) if sp else "")
                       for s, v in m.get("points_ms", {}).items()) or "-"
        ar = "[{:.2f}, {:.2f}]".format(*sp["a_ms_range"]) if sp else "-"
        br = "[{:.3f}, {:.3f}]".format(*sp["b_us_per_token_range"]) if sp else "-"
        fs = (f"{m['fixed_share']:.3f} at {m['fixed_share_at']}" + (" [{:.3f}, {:.3f}]".format(*sp["fixed_share_range"]) if sp else "")
              if "fixed_share" in m else "-")
        out.append(f"| {k} | {m['a_ms']:.2f} | {m['b_us_per_token']:.3f} | {m['source']} | {pts} | {ar} | {br} | {fs} |")
    out += ["", "| scenario | line | chunk | groups | C | prefill end s | TTFT own-end mean s | step ms | accept | decode s | wave tok/s | ratio to first |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in res["rows"]:
        out.append(f"| {r['scenario']} | {r['line']} | {r['chunk']} | {r['groups']} | {r['concurrency']} | {r['prefill_end_s']:.3f} | "
                   f"{r['ttft_own_mean_s']:.3f} | {fmt(r.get('decode_step_ms'), '.2f')} | {fmt(r.get('acceptance'), '.2f')} | "
                   f"{fmt(r.get('decode_s'), '.3f')} | {fmt(r.get('tok_per_s'), '.1f')} | {fmt(r.get('tok_per_s_ratio_to_first'), '.2f')} |")
    return "\n".join(out) + "\n"


STEP_COMPARE_KINDS = ("decode", "mix", "mix-full-budget")


def step_bins(run, pool_ranks=False):
    """{(kind, rank, bin): (median round ms, n)} of one decomposition's step_table (STEP_COMPARE_KINDS); with
    pool_ranks rank is "all" and a bin's median the n-weighted median of the ranks' medians."""
    st = run.get("step_table")
    if not st:
        raise ValueError(f"{run.get('label')}: no step_table (decompose with --step-table)")
    raw = collections.defaultdict(list)
    for r, x in st["ranks"].items():
        for b, v in (x.get("clean_steps") or {}).items():
            raw[("decode", r, b)].append((v["step_ms_median"], v["n"]))
        m = x.get("mix_rounds") or {}
        for b, v in (m.get("bins") or {}).items():
            if v.get("n"):
                raw[("mix", r, b)].append((v["round_ms_median"], v["n"]))
        if (m.get("full_budget") or {}).get("n"):
            raw[("mix-full-budget", r, f"{m['budget_tokens']} tokens")].append(
                (m["full_budget"]["round_ms_median"], m["full_budget"]["n"]))
    if not pool_ranks:
        return {k: v[0] for k, v in raw.items()}
    pooled = collections.defaultdict(list)
    for (kind, _, b), v in raw.items():
        pooled[(kind, "all", b)] += v
    out = {}
    for k, rows in pooled.items():
        flat = sorted(ms for ms, n in rows for _ in range(n))
        out[k] = (flat[len(flat) // 2], sum(n for _, n in rows))
    return out


def step_compare(specs, min_n=20, pool_ranks=False):
    """specs: [(label, decomposition JSON path)] x 2, A then B. Per (kind, rank, bin) in both with >= min_n rounds
    each: A and B median round ms, n, and B / A; per kind the matched bins' count, summed rounds and the median, p10
    and p90 of the ratios, and the bins left out (too few rounds, one side only)."""
    if len(specs) != 2:
        raise ValueError(f"--step-compare takes two LABEL=JSON, got {len(specs)}")
    sides = []
    for label, path in specs:
        with open(path) as f:
            runs = json.load(f)
        if len(runs) != 1:
            raise ValueError(f"--step-compare {label}: {path} holds {len(runs)} runs; give a one-run decomposition")
        sides.append({"label": label, "file": path, "sha256": sha256(path),
                      "decode_log_interval": runs[0].get("decode_log_interval"),
                      "window": (runs[0].get("step_table") or {}).get("window"), "bins": step_bins(runs[0], pool_ranks)})
    a, b = sides[0]["bins"], sides[1]["bins"]
    order = {k: i for i, k in enumerate(STEP_COMPARE_KINDS)}
    def key(k):
        kind, rank, name = k
        head, _, ctx = name.partition("/")
        digits = "".join(ch for ch in head if ch.isdigit())
        return (order[kind], str(rank), int(digits) if digits else -1, ctx, name)
    rows, kinds = [], {}
    for kind in STEP_COMPARE_KINDS:
        kinds[kind] = {"matched": 0, "rounds_a": 0, "rounds_b": 0, "ratio_median": None, "ratio_p10": None,
                       "ratio_p90": None, "below_min_n": 0, "only_a": 0, "only_b": 0}
    for k in sorted(set(a) | set(b), key=key):
        s = kinds[k[0]]
        if k not in b:
            s["only_a"] += 1
            continue
        if k not in a:
            s["only_b"] += 1
            continue
        (ma, na), (mb, nb) = a[k], b[k]
        if na < min_n or nb < min_n:
            s["below_min_n"] += 1
            continue
        rows.append({"kind": k[0], "rank": k[1], "bin": k[2], "a_ms": ma, "a_n": na, "b_ms": mb, "b_n": nb,
                     "ratio": mb / ma if ma else None})
        s["matched"] += 1; s["rounds_a"] += na; s["rounds_b"] += nb
    for kind, s in kinds.items():
        ratios = [r["ratio"] for r in rows if r["kind"] == kind and r["ratio"] is not None]
        if ratios:
            s.update(ratio_median=statistics.median(ratios), ratio_p10=percentile(ratios, .1),
                     ratio_p90=percentile(ratios, .9))
    return {"labels": [x["label"] for x in sides], "min_n": min_n, "pool_ranks": pool_ranks,
            "sides": [{k: v for k, v in x.items() if k != "bins"} for x in sides], "rows": rows, "kinds": kinds}


def step_compare_markdown(res):
    A, B = res["labels"]
    out = [f"step tables {B} / {A}: bins with at least {res['min_n']} rounds on both sides"
           + (", ranks pooled" if res["pool_ranks"] else ""),
           "", f"| kind | rank | bin | {A} ms (n) | {B} ms (n) | {B} / {A} |", "|---|---|---|---|---|---|"]
    for r in res["rows"]:
        out.append(f"| {r['kind']} | {r['rank']} | {r['bin']} | {r['a_ms']:.2f} ({r['a_n']}) | {r['b_ms']:.2f} "
                   f"({r['b_n']}) | {fmt(r['ratio'], '.3f')} |")
    out += ["", f"| kind | matched bins | rounds {A} / {B} | median {B} / {A} [p10, p90] | bins below min n | "
            f"only {A} | only {B} |", "|---|---|---|---|---|---|---|"]
    for kind, s in res["kinds"].items():
        out.append(f"| {kind} | {s['matched']} | {s['rounds_a']} / {s['rounds_b']} | {fmt(s['ratio_median'], '.3f')} "
                   f"[{fmt(s['ratio_p10'], '.3f')}, {fmt(s['ratio_p90'], '.3f')}] | {s['below_min_n']} | "
                   f"{s['only_a']} | {s['only_b']} |")
    iv = [x["decode_log_interval"] for x in res["sides"]]
    if iv[0] != iv[1]:
        out += ["", f"note: decode log intervals differ ({A} {iv[0]}, {B} {iv[1]})"]
    if any((x or 0) > 1 for x in iv):
        out += ["", "note: Mix rounds are upper bounds above --decode-log-interval 1"]
    return "\n".join(out) + "\n"


# --step-kinds: one serving window as a few kinds of attention-DP round, with their share of rank time (the weights of a
# step proxy's estimate of a change's full-run effect) and the shapes a proxy must reproduce
STEP_KIND_DECODE_EDGES = (16, 32, 64, 128, 168)  # decode-only bins: the padded graph batch (--cudagraph-capture-sizes)
STEP_KIND_MIX_EDGES = (20, 40, 70, 100)          # mixed bins: decode requests per rank (median over the ranks)
STEP_KIND_CLASS = {"Prefill": "prefill", "Mix": "mixed", "Decode": "decode"}
STEP_KIND_DECODE_ROW_KERNELS = r"^gluon_dsv41_selected_attention_gfx950$"
STEP_KIND_PROMPT_KERNELS = r"^gluon_dsv4_prefill|^_prefill_indices_kernel$"
# parts whose work is per decoding request (its context): in a mixed round its decode rows cost what they cost in a
# decode-only step; the other parts run every row of the round alike (MoE, dense, norms, peer wait)
STEP_KIND_REQUEST_PARTS = ("attention", "indexer+topk", "KV cache writes", "sampling+verification", "DSpark draft")


def _graph_bin(n, edges):
    """'gE': the smallest edge E >= n (the graph a decode-only round of n requests per rank replays); '>LAST' above."""
    for e in edges:
        if n <= e:
            return f"g{e}"
    return f"g>{edges[-1]}"


def _mix_bin(n, edges):
    lo = 0
    for e in edges:
        if n < e:
            return f"d{lo}-{e - 1}"
        lo = e
    return f"d{lo}+"


def _ctx_label(n):
    return "cnone" if n is None else "c" + ctx_bucket(n)


@dataclass(frozen=True, kw_only=True)
class RankLimits:
    """One replay configuration for both clock readers and the local scheduler."""

    ranks: int
    width: int
    slots: int
    budget: int
    chunk: int
    window: int

    def __post_init__(self):
        if self.ranks != 8 or self.width != 6:
            raise ValueError("expected T or V, DP8 and verification width six")
        if min(self.slots, self.budget, self.chunk) < 1:
            raise ValueError("requires T or V, five proposals and positive limits")

    def fits(self, live, tokens):
        return live <= self.slots and tokens <= self.budget


def rank_rounds(point, engine, limits, horizon):
    """Extract rank-local dispatch, completion proxy and work from server logs using only the profile origin."""
    from batch_log import (_profile_bounds, ROUND_LINE_KINDS, line_decode_rows, line_prompt_tokens,
                           parse_vllm_steps, indexed_vllm_groups)

    ranks, width = limits.ranks, limits.width
    if engine not in ("T", "V"):
        raise ValueError("expected T or V, DP8 and verification width six")
    origin = _profile_bounds(point)[0]
    start = origin / 1e9
    streams = [[] for _ in range(ranks)]
    if engine == "T":
        with (point / "server.stderr.log").open(errors="replace") as f:
            events = parse_lines(line for line in f if " batch." in line)
        for e in events:
            if e["kind"] in ROUND_LINE_KINDS and start <= e["ts"] < start+horizon:
                rows = streams[e["dp_rank"]]
                rows.append([len(rows), round(e["ts"]*1e9)-origin, None, line_decode_rows(e),
                             line_prompt_tokens(e, width), e.get("new_seq", 0)])
        for rows in streams:
            for row, after in zip(rows, rows[2:]):
                row[2] = after[1]
    else:
        with (point / "server.stdout.log").open(errors="replace") as f:
            steps, _, _ = parse_vllm_steps(f, [])
        groups, _ = indexed_vllm_groups(steps, start, start+horizon, ranks)
        for group in groups:
            for d, s in enumerate(group):
                if s["gen_tokens"] != width*s["gen_reqs"]:
                    raise ValueError("unexpected verification width")
                streams[d].append([s["i"], round(s["start"]*1e9)-origin, round(s["end"]*1e9)-origin,
                                   s["gen_reqs"], s["ctx_tokens"], s["ctx_reqs"]])
    for rows in streams:
        if not rows or any(not limits.fits(g+c, g*width+p) or p < 0 for _, _, _, g, p, c in rows):
            raise ValueError("missing rank or incompatible budget")
    return dict(engine=engine, streams=streams)


def _ts_profile_indices(db):
    first, last, count, complete = db.execute(
        "select min(i),max(i),count(*),sum(complete) from groups "
        "where window in ('sending','grace','cancel_wait')").fetchone()
    if not count or complete != count or last-first+1 != count:
        raise ValueError("need contiguous complete TokenSpeed profile groups")
    return range(first, last+1)


def rank_observations(engine, database, links, credits, path, *, limits):
    """Reduce authenticated request-work joins to profile admissions and local calendars. Keep sparse indices."""
    import sqlite3
    from contextlib import closing
    import orjson

    def read(source):
        return closing(sqlite3.connect(source.resolve(strict=True).as_uri()+"?mode=ro&immutable=1", uri=True))

    ts = engine == "T"
    if engine not in ("V", "T"):
        raise ValueError("unknown engine")
    with read(database) as db, read(credits) as native:
        summary = json.loads(db.execute("select value from meta where name='summary'").fetchone()[0])
        if summary["engine"] != ("tokenspeed" if ts else "vllm"):
            raise ValueError("wrong engine")
        returns = dict(native.execute("select credit,receive_mono_ns from attempts where phase_index=1"))
        admissions = {(d, k): (credit, first, pos, orjson.loads(q), rid) for d, k, credit, first, pos, q, rid in
                      db.execute("select dp,k,credit,first_i,first_row,queue,rid from admission where phase_index=1")}
        ranks = [dict(requests={}, rounds=[]) for _ in range(limits.ranks)]
        counts = collections.Counter()
        with links.open("rb") as src:
            for line in src:
                r = orjson.loads(line)
                if "profile" not in r["labels"]:
                    continue
                d, k = r["dp"], r["key"]
                credit, first, pos, q, rid = admissions.pop((d, k))
                obs, w, client = r["observation"], r["work"], r["client"]
                receipt = returns.pop(credit)
                if (credit, rid, receipt) != (obs["credit"], r["rid"], obs["clocks"]["receive"]):
                    raise ValueError("identity or receipt mismatch")
                ready = q["registered"] if ts else q["register"][1]
                if w["prompt"] - w["cached"] + w["replay"] != w["scheduled"] or first is None:
                    raise ValueError("unsupported request")
                ranks[d]["requests"][k] = dict(
                    k=k, credit=credit, ready=ready, receipt=receipt, first=first, pos=pos,
                    release=q["release"][0] if ts else None, start=obs["clocks"]["start"],
                    key=[client["conversation_id"], client["turn_index"]] if client else None,
                    length=w["prompt"], hit=w["cached"], replay=w["replay"], chunks=[],
                    scheduled=w["scheduled"], n=w["advancing"], tail=w["rows"]-w["advancing"],
                    output=w["handed"], cancel=w["cancelled"], expected_chunks=w["chunks"],
                    first_service=r["service_ns"]["first"], last_service=r["service_ns"]["last"],
                    finish=r["service_ns"]["finish"], admit=r["service_ns"]["admit"])
                counts.update({key: w[key] for key in ("scheduled", "chunks", "rows", "advancing", "handed", "cancelled")})
        if admissions or returns:
            raise ValueError("missing profile requests")
        # Later probes can reuse the same ranks after the profiling client closes.
        if ts:
            indices = _ts_profile_indices(db)
            last_profile = indices[-1]
        else:
            last_profile, = db.execute("select max(i) from groups where dispatch_wall_ns < ?",
                                       (summary["profile_ns"][-1],)).fetchone()
        # Process only actual launches. Neither absent worker results nor marker timestamps are synthesized.
        for d, rank in enumerate(ranks):
            req = rank["requests"]
            if ts:
                first = indices[0]
                rank["prompt_order"] = []
            else:
                first = min(r["first"] for r in req.values())
            cancel = min((r["receipt"] for r in req.values() if r["cancel"]), default=math.inf)
            for i, live, tokens, chunks, host, rows in db.execute(
                    "select i,live,tokens,chunks,host,rows from launch where dp=? and i between ? and ? order by dispatch",
                    (d, first, last_profile)):
                h = orjson.loads(host)
                gate = h["agreement"][0] if ts else h.get("schedule")
                done = h.get("commit") if ts else h.get("update", [None, None])[1]
                if live and gate is None:
                    raise ValueError("missing schedule for live launch")
                g = live - chunks
                p = tokens - limits.width*g
                if p < 0 or (p > 0) != bool(chunks) or not limits.fits(live, tokens):
                    raise ValueError(f"unsupported width or rank budget at {d}/{i}")
                rank["rounds"].append([i, gate, done, g, p, chunks])
                counts.update(local=1, observed_rows=g, observed_tokens=p, observed_chunks=chunks)
                if chunks or (live and gate >= cancel):
                    for pos, (k, n, category, *_) in enumerate(orjson.loads(rows)):
                        r = req[k]
                        if category == "prompt":
                            if not r["chunks"] and (r["first"] != i or r["pos"] != pos or gate < r["ready"]):
                                raise ValueError(f"invalid first use at {d}/{i}/{k}")
                            r["chunks"].append([i, n])
                            if ts:
                                rank["prompt_order"].append([i, k, n])
                        if r["cancel"] and gate > r["receipt"]:
                            counts["after_return_tokens" if category == "prompt" else "after_return_rows"] += (
                                n if category == "prompt" else 1)
            rank["requests"] = list(req.values())
            if ts:
                if [r[0] for r in rank["rounds"]] != list(indices):
                    raise ValueError(f"incomplete profile calendar on rank {d}")
                if len(rank["prompt_order"]) != sum(r[-1] for r in rank["rounds"]):
                    raise ValueError(f"prompt row count mismatch on rank {d}")
                rank["requests"].sort(key=lambda r: r["k"])
                if any(a["ready"] > b["ready"] for a, b in zip(rank["requests"], rank["requests"][1:])):
                    raise ValueError(f"registration disagrees with submission order on rank {d}")
            last = 0
            for r in rank["requests"]:
                if sum(v for _, v in r["chunks"]) != r["scheduled"] or len(r["chunks"]) != r["expected_chunks"]:
                    raise ValueError("incomplete prompt support")
                counts["overtaken"] += r["first"] < last
                last = max(last, r["first"])
                counts["requests"] += 1
                counts["tail"] += r["tail"]
                counts["late_finish"] += r["cancel"] and r["receipt"]-r["ready"] < r["finish"]-r["admit"]
                if ts and r["release"] != r["chunks"][-1][0]+r["n"]+r["tail"]:
                    counts["release_difference"] += 1
        result = dict(engine=engine, counts=counts, ranks=ranks, windows=summary["windows_ns"],
                      prefixes=summary["client_prefixes"], coverage=summary["counts"])
        with path.open("xb") as out:
            out.write(orjson.dumps(result))
        return {k: v for k, v in result.items() if k != "ranks"}


def tokenspeed_groups(data, *, limits):
    """Return only proven shared openings. Zero extends on all peers leave the group vote unknown."""
    ranks = data["ranks"]
    if data["engine"] != "T" or len(ranks) != limits.ranks:
        raise ValueError("need all TokenSpeed ranks")
    groups = {}
    for peers in zip(*(rank["rounds"] for rank in ranks), strict=True):
        i = peers[0][0]
        if any(row[0] != i for row in peers) or i in groups:
            raise ValueError("unaligned TokenSpeed group")
        groups[i] = "group" if any(row[5] for row in peers) else "unknown"
    audits = []
    for rank in ranks:
        starts = collections.Counter(r["first"] for r in rank["requests"])
        ready = sorted(r["ready"] for r in rank["requests"])
        completed = sorted(r["chunks"][-1][0] for r in rank["requests"])
        counts = collections.Counter()
        for i, gate, _, _, _, chunks in rank["rounds"]:
            if groups[i] == "unknown":
                continue
            pending = bisect.bisect_right(ready, gate) - bisect.bisect_left(completed, i)
            counts.update(empty=int(not chunks), empty_with_demand=int(not chunks and pending > 0),
                          starts=starts[i], continuations=chunks-starts[i],
                          continuation_only=int(chunks > 0 and not starts[i]))
        audits.append(counts)
    total = collections.Counter()
    for counts in audits:
        total.update(counts)
    return [groups] * limits.ranks, dict(groups=collections.Counter(groups.values()), ranks=audits, total=total)


class RankCalendar:
    """One local stream of observed prompt opportunities with simulated admission, chunking and decode occupancy."""

    def __init__(self, rounds, engine, *, limits):
        if engine not in ("T", "V"):
            raise ValueError("requires T or V, five proposals and positive limits")
        self.engine, self.limits = engine, limits
        self.window = limits.window if engine == "T" else 0
        self.rounds = rounds
        self.done = {i: done for i, _, done, *_ in rounds}
        if not rounds or any(a[0] >= b[0] or (a[1] and b[1] and a[1] > b[1]) for a, b in zip(rounds, rounds[1:])):
            raise ValueError("need strictly indexed dispatches in time order")
        self.waiting, self.partial, self.ends = [], collections.deque(), []
        self.deferred = set()
        self.openings = [(t, i) for i, t, _, _, p, _ in rounds if p]
        self.changed = collections.Counter()
        self.used = {}
        self.requests = []
        self.counts = collections.Counter()

    def use_permissions(self, modes):
        """Replace work-derived gates on the same local indices for a conditional replay."""
        valid = {"allow", "defer", "dummy"} if self.engine == "V" else {"group", "unknown"}
        if modes.keys() != self.done.keys() or not set(modes.values()) <= valid:
            raise ValueError("incompatible permission calendar")
        self.deferred = {i for i, mode in modes.items() if mode == "defer"}
        self.openings = [(t, i) for i, t, end, *_ in self.rounds
                         if modes[i] not in ("dummy", "unknown") and t is not None and end is not None]

    def add(self, row):
        import heapq
        if row["scheduled"] <= 0 or min(row["tail"], row["n"]) < 0:
            raise ValueError("invalid service demand")
        row.update(placed=[], left=row["scheduled"])
        heapq.heappush(self.waiting, (row["ready"], row["k"], row))
        self.requests.append(row)

    def open(self, t, i, *, order=None):
        """Return the requests whose last prompt chunk fits at this observed local opening."""
        import heapq
        while self.ends and self.ends[0] < i:
            heapq.heappop(self.ends)
        active = len(self.ends)
        space = self.limits.budget - active*self.limits.width
        selected, pending, complete = 0, [], []
        deferred = []
        while space > 0 and active+selected < self.limits.slots:
            if self.partial and i not in self.deferred:
                row = self.partial.popleft()
            elif self.waiting and self.waiting[0][0] <= t:
                # vLLM subtracts the replay window from the effective hit
                # before applying the one-token exemption at the queue head.
                if i in self.deferred and self.waiting[0][-1]["scheduled"] > 1:
                    break
                row = heapq.heappop(self.waiting)[-1]
            else:
                break
            if t < row["ready"]:
                raise ValueError("served before admission")
            lone = active+selected == 0 and not self.partial and (not self.waiting or self.waiting[0][0] > t)
            capped = not lone and space > self.limits.chunk
            take = min(row["left"], self.limits.chunk if capped else space)
            if self.window:
                if 0 < row["left"]-take < self.window:
                    take = row["left"]-self.window
                replay = row["replay"] if not row["placed"] else 0
                if take <= replay:
                    if row["placed"]:
                        pending.append(row)
                    else:
                        deferred.append((row["ready"], row["k"], row))
                    continue
            row["placed"].append((i, take))
            row["left"] -= take
            selected += 1
            space -= take
            if row["left"]:
                pending.append(row)
                # The fused serial policy stops on an uncapped partial,
                # even when protecting the final window left space.
                if self.engine == "T" and not capped:
                    break
                continue
            n = row["n"]
            end = i+n+row["tail"]
            if end > i:
                heapq.heappush(self.ends, end)
                self.changed[i+1] += 1
                self.changed[end+1] -= 1
            row.update(final=i, release_index=end)
            if i in self.done and i+n in self.done and self.done[i] is not None and self.done[i+n] is not None:
                row.update(pair=(self.done[i], self.done[i+n]))
            complete.append(row)
        for item in deferred:
            heapq.heappush(self.waiting, item)
        if order is not None:
            # Native execution rotates completed prompts ahead of the
            # incomplete suffix, preserving selection order within each.
            for row in complete + pending:
                if row["placed"][-1][0] == i:
                    order.append([i, row["k"], row["placed"][-1][1]])
        pending.extend(self.partial)
        if self.engine == "T":
            pending.sort(key=lambda r: (r["ready"], r["k"]))
        self.partial = collections.deque(pending)
        self.used[i] = (self.limits.budget-active*self.limits.width-space, selected)
        return complete

    def activity(self):
        """Yield observed launches only, with modeled local decode, prompt and chunk counts."""
        occupied = 0
        previous = self.rounds[0][0]-1
        for i, gate, done, g, p, chunks in self.rounds:
            for j in range(previous+1, i+1):
                occupied += self.changed[j]
            tokens, used = self.used.get(i, (0, 0))
            if occupied < 0 or not self.limits.fits(occupied+used, tokens+self.limits.width*occupied):
                raise ValueError(f"capacity violation at {i}")
            yield i, gate, (g, p, chunks), (occupied, tokens, used), i-previous-1
            previous = i

    def audit(self):
        counts = self.counts.copy()
        for _, _, (g, p, chunks), (occupied, tokens, used), gap in self.activity():
            if gap:
                counts["unsupported"] += gap
            counts["peak"] = max(counts["peak"], occupied+used)
            counts.update(local=1, rows=occupied, actual_rows=g, tokens=tokens, actual_tokens=p,
                          chunks=used, actual_chunks=chunks, extra=max(0, occupied-g), vacant=max(0, g-occupied),
                          token_l1=abs(tokens-p), same=int((occupied, tokens, used) == (g, p, chunks)))
        for r in self.requests:
            counts["requests"] += 1
            counts["unselected"] += not r["placed"]
            counts["unfinished_prompt"] += bool(r["left"])
            counts["no_pair"] += "pair" not in r
            counts["prompt_residue"] += r["left"]
            if "first" in r and r["placed"]:
                start = r["placed"][0][0]
                counts["same_first"] += start == r["first"]
                counts["same_chunks"] += r["placed"] == list(map(tuple, r["chunks"]))
                counts["early"] += start < r["first"]
                counts["late"] += start > r["first"]
                counts["first_l1"] += abs(start-r["first"])
                if r["release"] is not None:
                    counts["same_release"] += r.get("release_index") == r["release"]
                if "pair" in r and not r["cancel"]:
                    counts["timed"] += 1
                    counts["finish_l1_ns"] += abs((r["pair"][1]-r["ready"]) - (r["last_service"]-r["admit"]))
        return counts


def rank_check(data, *, limits, permissions=None):
    """Test selection given actual rank admission, hit, number of advances and trailing rows, without client scheduling."""
    out = []
    for dp, rank in enumerate(data["ranks"]):
        clock = RankCalendar(rank["rounds"], data["engine"], limits=limits)
        if permissions is not None:
            clock.use_permissions(permissions[dp])
        for r in rank["requests"]:
            clock.add(r)
        order = [] if "prompt_order" in rank else None
        for t, i in clock.openings:
            clock.open(t, i, order=order)
        if order is not None:
            expected = rank["prompt_order"]
            clock.counts.update(ordered_chunks=len(expected),
                                same_order=sum(a == b for a, b in zip(order, expected)),
                                order_exact=int(order == expected))
            actual_last = predicted_last = 0
            for r in clock.requests:
                actual = r["first"]
                predicted = r["placed"][0][0] if r["placed"] else 0
                inverted = actual < actual_last
                earlier = 0 < predicted < predicted_last
                clock.counts.update(inversions=int(inverted), predicted_inversions=int(earlier),
                                    same_inverted_first=int(inverted and earlier and actual == predicted))
                actual_last = max(actual_last, actual)
                predicted_last = max(predicted_last, predicted)
        first = next((r for r in clock.requests if r["placed"] and r["placed"][0][0] != r["first"]), None)
        out.append(dict(audit=clock.audit(), mismatch=first))
    return out


class ServiceClock:
    """Profile round completions for an offline client. Check demand against the supplied rounds, never clip it to fit."""

    def __init__(self, rows, origin_ns, lag, *, reserve=False):
        self.done = []
        self.prompt = []
        self.dispatch = []
        self.chunks = []
        self.capacity = []
        self.untimed = 0
        self.totals = collections.Counter()
        for i, r in enumerate(rows):
            kind = r["kind"]
            self.totals[kind + "_rows"] += r["G"]
            self.totals[kind + "_prompt"] += r["P"]
            if r["ms"] is None or i + lag >= len(rows):
                self.untimed += r["G"]
                continue
            if len(self.done) != i or r["ms"] < 0:
                raise ValueError("missing interior or negative interval")
            self.totals[kind + "_row_ms"] += r["G"] * r["ms"]
            self.totals[kind + "_ms"] += r["ms"]
            self.done.append(round(rows[i + lag]["t"] * 1e9) - origin_ns + round(r["ms"] * 1e6))
            self.capacity.append(r["G"])
            if r["P"]:
                self.dispatch.append(round(r["t"] * 1e9) - origin_ns)
                self.prompt.append((self.done[-1], i))
                self.chunks.append(r["chunks"])
        if not self.prompt or self.done != sorted(self.done):
            raise ValueError("need ordered round results with prompt work")
        self.change = [0] * (len(self.done) + 1)
        self.ends = [0] * len(self.prompt)
        self.remaining = self.capacity.copy() if reserve else None

    @classmethod
    def from_point(cls, point, engine, ranks, width, tol_s, horizon_s, *, reserve=False):
        """Only the phase origin and round log enter. Discard work beyond the nominal sending and grace horizon."""
        from batch_log import joint_point, ROUND_LAG

        marks, rows, _, _ = joint_point(point, engine, ranks, width, tol_s)
        origin = int(marks[0])
        return cls([r for r in rows if r["t"] < origin / 1e9 + horizon_s], origin, ROUND_LAG if engine == "T" else 0, reserve=reserve)

    def assign(self, start, expected, steps):
        """Place first output on a nearby prompt round and advance through consecutive rounds. No invented suffix."""
        lo = bisect.bisect_left(self.prompt, (start,))
        if lo == len(self.prompt) or expected > self.done[-1]:
            return None
        j = bisect.bisect_left(self.prompt, (expected,), lo)
        if j == len(self.prompt) or (j > lo and expected - self.prompt[j-1][0] <= self.prompt[j][0] - expected):
            j -= 1
        if self.remaining is not None:
            chosen = self._reserve(j, start, steps)
            self.totals["displaced"] += int(chosen != j)
            if chosen is None:
                self.totals["no_slot"] += 1
                return None
            j = chosen
        first, i = self.prompt[j]
        self.ends[j] += 1
        self.change[i+1] += 1
        self.change[min(i+steps+1, len(self.done))] -= 1
        return (first, self.done[i+steps]) if i+steps < len(self.done) else None

    def _reserve(self, j, start, steps):
        # A blocked round also blocks every later start up to that round's own prompt.
        j = max(j, bisect.bisect_left(self.dispatch, start))
        while j < len(self.prompt):
            if self.ends[j] >= self.chunks[j]:
                j += 1
                continue
            begin = self.prompt[j][1] + 1
            end = min(begin + steps, len(self.remaining))
            try:
                blocked = self.remaining.index(0, begin, end)
            except ValueError:
                for i in range(begin, end):
                    self.remaining[i] -= 1
                return j
            j += 1
            while j < len(self.prompt) and self.prompt[j][1] < blocked:
                j += 1
        return None

    def audit(self):
        occupied = list(itertools.accumulate(self.change))[:-1]
        excess = [max(0, n-c) for n, c in zip(occupied, self.capacity)]
        prompts = [max(0, n-c) for n, c in zip(self.ends, self.chunks)]
        return dict(self.totals, rounds=len(occupied), timed_rows=sum(self.capacity), untimed_rows=self.untimed,
                    advancing=sum(occupied), excess_rows=sum(excess), excess_rounds=sum(x > 0 for x in excess),
                    prompt_excess=sum(prompts), prompt_rounds=len(prompts), prompt_chunks=sum(self.chunks))


def step_rounds(events, window, tol_s=0.02, lag=1, verify_rows=6, max_context_age_s=300.0):
    """The attention-DP rounds dispatched in window=(t0, t1), paired and timed by batch_log.dp_rounds (the one owner
    of both: every rank's Prefill/Mix/Decode lines within tol_s of the round's first line; a round's time is the gap
    between the dispatches of rounds i+lag and i+lag+1: TokenSpeed writes a round's line when it dispatches the round,
    and its overlap scheduler dispatches round i+1 once round i-1's results are in, so at lag=1, batch_log.ROUND_LAG,
    that gap is round i's GPU time; lag=0: the gap after its own line, e2e_decompose --step-table's convention). Per
    rank and round: class (prefill: every row extends; mixed: decode rows
    ride along; decode: a decode-only round), decode requests (#running-req, less #new-seq on a Prefill/Mix line),
    their context (a Decode line's avg_seq_len, the mean tokens per running request; on a Prefill/Mix line the rank's
    Decode lines' avg_seq_len interpolated in time, None when its nearest Decode line is over max_context_age_s away),
    prompt tokens computed (#new-token less verify_rows per decode
    request), prefill requests (#new-seq), #cached-token and #queue-req. Only every round's line gives every round
    (--decode-log-interval 1); above 1 the decode-only rounds between Decode lines are not seen."""
    from batch_log import dp_rounds, line_decode_rows, line_prompt_tokens
    rounds = dp_rounds(events, tol_s, lag)
    dec = collections.defaultdict(lambda: ([], []))
    for e in sorted((e for e in events if e.get("kind") == "Decode" and e.get("ts") is not None
                     and e.get("avg_seq_len") is not None), key=lambda e: e["ts"]):
        dec[e["dp_rank"]][0].append(e["ts"]); dec[e["dp_rank"]][1].append(e["avg_seq_len"])

    def context(rank, t):
        ts, vs = dec.get(rank, ([], []))
        if not ts:
            return None
        k = bisect.bisect_left(ts, t)
        near = min(abs(t - ts[k - 1]) if k else math.inf, abs(ts[k] - t) if k < len(ts) else math.inf)
        if near > max_context_age_s:
            return None
        if k == 0:
            return vs[0]
        if k == len(ts) or ts[k] == ts[k - 1]:
            return vs[k - 1]
        return vs[k - 1] + (vs[k] - vs[k - 1]) * (t - ts[k - 1]) / (ts[k] - ts[k - 1])

    out = []
    for rnd in rounds:
        t, by, ms = rnd["ts"], rnd["lines"], rnd["ms"]
        if not (window[0] <= t < window[1]):
            continue
        ranks = {}
        for r, e in by.items():
            cls = STEP_KIND_CLASS[e["kind"]]
            d, p = line_decode_rows(e), line_prompt_tokens(e, verify_rows)
            if cls == "decode":
                ns, c, cached = 0, e.get("avg_seq_len"), 0
            else:
                ns, c, cached = e.get("new_seq", 0), context(r, e["ts"]) if d else None, e.get("cached_token", 0)
            ranks[r] = {"class": cls, "decode": d, "context": c, "prompt_tokens": p, "new_seq": ns,
                        "new_token": e.get("new_token", 0) if cls != "decode" else 0, "cached_token": cached,
                        "queue": e.get("queue"), "running": e.get("running", 0)}
        out.append({"ts": t, "ms": ms, "ranks": ranks, "spread_ms": (max(e["ts"] for e in by.values()) - t) * 1e3})
    return out


def joint_class(ranks):
    """A round's class over its ranks: mixed when any rank's line is a Mix line or prefill and decode-only lines meet
    (the round carries prompt tokens and decode rows), prefill when every line extends only, else decode."""
    cls = {x["class"] for x in ranks.values()}
    if "mixed" in cls or ("prefill" in cls and "decode" in cls):
        return "mixed"
    return "prefill" if "prefill" in cls else "decode"


def round_kind(rnd, decode_edges=STEP_KIND_DECODE_EDGES, mix_edges=STEP_KIND_MIX_EDGES, stall_ms=1000.0,
               split_extend=None):
    """The kind name of one round: 'stall' when its time is above stall_ms (not a step: host or collective stalls);
    decode rounds 'dec-gE-cCTX' by the padded graph batch of the rank with the most requests (DP ranks step together, so
    the round lasts as long as its slowest rank) and that context bucket; mixed rounds 'mix-dLO-HI-cCTX' by the median
    decode requests over the ranks and the largest context; 'prefill' for a round in which every row extends.
    split_extend (the window's rank count): a mixed kind's name ends in '-xall' when every one of those ranks extends
    (a Prefill/Mix line) and '-xpart' when some rank only decodes or has no line (a prefill gate that lets each rank
    extend when it has a prompt: the light ranks run out of prompts)."""
    if rnd["ms"] is not None and rnd["ms"] > stall_ms:
        return "stall"
    j = joint_class(rnd["ranks"]); xs = list(rnd["ranks"].values())
    ctx = max((x["context"] for x in xs if x["decode"] and x["context"] is not None), default=None)
    if j == "decode":
        return f"dec-{_graph_bin(max(x['decode'] for x in xs), decode_edges)}-{_ctx_label(ctx)}"
    if j == "mixed":
        name = f"mix-{_mix_bin(statistics.median(x['decode'] for x in xs), mix_edges)}-{_ctx_label(ctx)}"
        if split_extend:
            name += "-xall" if _extending(xs) >= split_extend else "-xpart"
        return name
    return "prefill"


def _extending(xs):
    return sum(1 for x in xs if x["class"] != "decode")


def extend_rank_profile(rounds, nranks):
    """Which ranks of a round extend (carry prompt tokens), in the decode_rank_profile order: per position i (0 = the
    busiest rank by decode requests; ties in rank order; a rank without a line is a non-extending 0) the share of the
    rounds in which that position extends, and the rounds per count of extending ranks."""
    if not rounds or not nranks:
        return [], {}
    hits = [0] * nranks; counts = collections.Counter()
    for r in rounds:
        xs = [r["ranks"][k] for k in sorted(r["ranks"])]
        xs = sorted(xs, key=lambda x: -x["decode"])[:nranks]
        counts[_extending(xs)] += 1
        for i, x in enumerate(xs):
            hits[i] += x["class"] != "decode"
    return [h / len(rounds) for h in hits], dict(sorted(counts.items()))


def extend_by_rank(shares, n_extend):
    """The positions a proxy lets extend: the n_extend positions that extend most often in the kind's rounds (ties to
    the busier position), as 1 (a prompt stream on that rank) or 0 (decode rows only)."""
    top = sorted(range(len(shares)), key=lambda i: (-shares[i], i))[:n_extend]
    return [1 if i in top else 0 for i in range(len(shares))]


def _dist(v):
    return {"p10": percentile(v, .1), "median": percentile(v, .5), "p90": percentile(v, .9),
            "mean": statistics.mean(v) if v else None, "n": len(v)}


def decode_rank_profile(rounds, nranks):
    """The decode requests of a lockstep round's ranks, busiest first: per position i (0 = the busiest rank of each
    round) the median over the rounds of the i-th largest rank's decode requests, a rank without a line counting 0.
    The ranks step together, so a round lasts as long as its busiest rank and its MoE exchange carries all ranks' rows:
    this is the composition a proxy puts on its ranks (rank i gets position i), keeping the busiest rank and the
    total."""
    if not rounds or not nranks:
        return []
    cols = [[] for _ in range(nranks)]
    for r in rounds:
        ds = sorted((x["decode"] for x in r["ranks"].values()), reverse=True)[:nranks]
        ds += [0] * (nranks - len(ds))
        for i, d in enumerate(ds):
            cols[i].append(d)
    return [statistics.median(c) for c in cols]


def step_kind_summary(rounds, span_s, verify_rows=6, requests=None, nranks=None):
    """One kind's figures over its rounds: rounds, share of the window's rank time, step ms, and the per-rank shapes
    (decode requests per rank, the most on one rank and, with nranks, per rank busiest first (decode_rank_profile),
    their context, prompt tokens and prefill requests per rank-step, verify rows, queue); requests (span records assigned to the kind's rounds) give the prefilled requests' prompt
    length and prefix-cache share, the batch lines' #cached-token its lower bound."""
    ms = [r["ms"] for r in rounds]
    xs = [x for r in rounds for x in r["ranks"].values()]
    dec = [x["decode"] for x in xs]
    ctx = [x["context"] for x in xs if x["decode"] and x["context"] is not None]
    pre = [x for x in xs if x["class"] != "decode"]
    cached = sum(x["cached_token"] for x in pre); computed = sum(x["prompt_tokens"] for x in pre)
    ext_share, ext_rounds = extend_rank_profile(rounds, nranks)
    out = {"rounds": len(rounds), "time_s": sum(ms) / 1e3, "share_of_rank_time": sum(ms) / 1e3 / span_s,
           # rounds x median step: the share where a logged round's gap may hold unlogged rounds (interval > 1)
           "share_rounds_x_median": len(ms) * statistics.median(ms) / 1e3 / span_s if ms else 0.0,
           "step_ms": _dist(ms),
           "decode_requests_per_rank": _dist(dec),
           "decode_requests_max_rank": _dist([max(x["decode"] for x in r["ranks"].values()) for r in rounds]),
           "decode_requests_by_rank": decode_rank_profile(rounds, nranks),
           "extend_ranks": _dist([_extending(r["ranks"].values()) for r in rounds]),
           "extend_share_by_rank": ext_share, "extend_ranks_rounds": ext_rounds,
           "decode_context_tokens": _dist(ctx),
           "verify_rows_per_rank": _dist([verify_rows * d for d in dec]),
           "prefill_tokens_per_step": _dist([x["prompt_tokens"] for x in pre]) if pre else _dist([0]),
           "prefill_requests_per_step": _dist([x["new_seq"] for x in pre]) if pre else _dist([0]),
           "prefill_tokens_sum_over_ranks": _dist([sum(x["prompt_tokens"] for x in r["ranks"].values()) for r in rounds]),
           "prefill_cached_share_batch_lines": cached / (cached + computed) if cached + computed else None,
           "queue_per_rank": _dist([x["queue"] for x in xs if x["queue"] is not None]),
           "running_per_rank": _dist([x["running"] for x in xs]),
           "ranks_with_line": _dist([len(r["ranks"]) for r in rounds])}
    if requests is not None:
        prompt = [q["prompt_tokens"] for q in requests]; hit = sum(q["cached_tokens"] for q in requests)
        out["prefilled_requests"] = {"n": len(requests), "prompt_tokens": _dist(prompt),
                                     "prefix_hit_share": hit / sum(prompt) if sum(prompt) else None,
                                     "sample": request_sample(requests)}
    return out


def request_sample(requests, n=256):
    """At most n [prompt tokens, cached tokens] pairs of a kind's prefilled requests, every len/n-th in the order they
    were scheduled (a systematic sample that keeps each request's own prompt and cached share): the prompts a proxy's
    stream draws so its prompt chunks run at the full run's spread of positions (a cold prompt computes from position
    0, a warm one from its cached prefix on) rather than at one median shape."""
    if not requests:
        return []
    step = max(len(requests) / n, 1.0)
    return [[requests[int(i * step)]["prompt_tokens"], requests[int(i * step)]["cached_tokens"]]
            for i in range(min(n, len(requests)))]


def _span_requests(spans_path, window):
    """(scheduled epoch s, prompt tokens, cached tokens) of each OTLP request span (serving/otlp_sink.py span_records)
    scheduled in window."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "serving"))
    from pathlib import Path
    from otlp_sink import span_records
    out = []
    for s in span_records(Path(spans_path))[0]:
        t = s["events"].get("scheduled"); a = s["attributes"]
        if t is None or a.get("gen_ai.usage.input_tokens") is None:
            continue
        t = t / 1e9
        if window[0] <= t < window[1]:
            out.append((t, int(a["gen_ai.usage.input_tokens"]), int(a.get("tokenspeed.prompt_cached_tokens") or 0)))
    return sorted(out)


def trace_mix_split(trace_json, decode_row_kernels=STEP_KIND_DECODE_ROW_KERNELS, prompt_kernels=STEP_KIND_PROMPT_KERNELS,
                    request_parts=STEP_KIND_REQUEST_PARTS):
    """A kernel trace's split of the prefill-carrying (Mix) step: kernel_components.py --trace's aggregate (its
    prefill-carrying and decode-only steps and per-symbol totals). Per prefill-carrying step: wall ms, the ms of the
    kernels that only decode rows run (decode_row_kernels, e.g. the decode sparse attention), of those only prompt
    tokens run (prompt_kernels) and the rest (every row: MoE, dense, norms, peer wait); the decode-only step's wall
    and parts; and kernel_components' attribution model (a Mix round's decode rows cost a decode-only step's parts:
    the upper end). Shares are of the prefill-carrying step's wall. trace_json may also be a step-proxy-spec/1 file
    that recorded such a split (its trace_mix_split, unchanged): the kernel traces themselves are seldom kept, so a
    spec regenerated from the same logs reuses the split its first writer reduced."""
    import re
    doc = json.load(open(trace_json))
    if doc.get("schema") == "step-proxy-spec/1":
        if not doc.get("trace_mix_split"):
            raise SystemExit(f"{trace_json}: a step-proxy spec without trace_mix_split")
        return doc["trace_mix_split"]
    agg = doc["aggregate"]
    pc, do = agg["by_type"].get("prefill-carrying"), agg["by_type"].get("decode-only")
    if not pc or not pc.get("steps"):
        return None
    n = pc["steps"]; wall = pc["wall_ms"] / n
    dr, pr, rest, dr_do = 0.0, 0.0, 0.0, 0.0
    for s in agg.get("symbols", []):
        if s["step_type"] == "decode-only" and re.search(decode_row_kernels, s["kernel"]):
            dr_do += s["total_ms"]
        if s["step_type"] != "prefill-carrying":
            continue
        if re.search(decode_row_kernels, s["kernel"]):
            dr += s["total_ms"]
        elif re.search(prompt_kernels, s["kernel"]):
            pr += s["total_ms"]
        else:
            rest += s["total_ms"]
    dstep = do["wall_ms"] / do["steps"] if do and do.get("steps") else None
    dshape = ((do or {}).get("shape") or {}).get("decode_requests") or {}
    return {"source": os.path.basename(trace_json), "prefill_carrying_steps": n, "step_wall_ms": wall,
            "mix_parts_ms_per_step": {k: v / n for k, v in pc.get("parts", {}).items()},
            "decode_only_parts_ms_per_step": {k: v / do["steps"] for k, v in (do or {}).get("parts", {}).items()}
            if dstep else {},
            "decode_only_requests_mean": dshape.get("mean"), "request_parts": list(request_parts),
            "decode_row_kernel_ms_per_decode_only_step": dr_do / do["steps"] if dstep else None,
            "decode_row_kernels": decode_row_kernels, "prompt_kernels": prompt_kernels,
            "decode_row_kernel_ms_per_step": dr / n, "prompt_kernel_ms_per_step": pr / n,
            "shared_kernel_ms_per_step": rest / n, "idle_ms_per_step": pc.get("idle_ms", 0.0) / n,
            "decode_row_kernel_share": dr / n / wall, "prompt_kernel_share": pr / n / wall,
            "decode_only_steps": do["steps"] if do else 0, "decode_only_step_wall_ms": dstep,
            "decode_requests_per_decode_only_step": (do.get("shape") or {}).get("decode_requests") if do else None,
            "attribution_upper_share": min(dstep / wall, 1.0) if dstep else None}


def trace_decode_share(trace, decode, prompt, verify_rows=6):
    """A mixed step's decode-row share under the trace's part model (share, the decode rows' ms per part, and the
    decode-row-only kernels' share at this decode count): per-request parts (trace["request_parts"]) at the
    traced decode-only step's ms scaled by decode / its mean decode requests (at most the mixed step's own ms of the
    part), every other part at the mixed step's ms times the decode rows' share of the round's rows
    (verify_rows x decode / (verify_rows x decode + prompt)); over the traced mixed step's wall."""
    if not trace or not trace.get("decode_only_requests_mean") or not trace.get("mix_parts_ms_per_step"):
        return None
    scale = decode / trace["decode_only_requests_mean"]
    rows = verify_rows * decode / max(verify_rows * decode + prompt, 1)
    parts = {}
    for part, mix_ms in trace["mix_parts_ms_per_step"].items():
        if part in trace["request_parts"]:
            parts[part] = min(trace["decode_only_parts_ms_per_step"].get(part, 0.0) * scale, mix_ms)
        else:
            parts[part] = mix_ms * rows
    kern = trace.get("decode_row_kernel_ms_per_decode_only_step")
    return {"share": min(sum(parts.values()) / trace["step_wall_ms"], 1.0), "parts_ms": parts,
            "decode_row_kernels_share": None if kern is None else
            min(kern * scale, trace["decode_row_kernel_ms_per_step"]) / trace["step_wall_ms"],
            "rows_share": rows, "request_scale": scale}


def step_kinds(events, window, tol_s=0.02, lag=1, verify_rows=6, decode_edges=STEP_KIND_DECODE_EDGES,
               mix_edges=STEP_KIND_MIX_EDGES, stall_ms=1000.0, coverage=0.95, spans=None, finished=None,
               interval=1, kinds_from=None, max_context_age_s=300.0, split_extend=False, shapes=False,
               shape_row_edges=None, shape_prompt_edges=None):
    """Classify every round of one window (step_rounds, round_kind) and summarize: per class (prefill / mixed / decode,
    jointly over the DP ranks, and per rank by its own line), per kind (step_kind_summary), the smallest set of kinds
    covering `coverage` of the rank time (largest shares first; stalls are not a kind), lockstep (ranks per round,
    dispatch spread, rounds whose ranks' own classes differ), stability (each third of the window), the lag check (the
    gap after the first mixed round following a decode round, at lag 0 and 1: a decode-sized gap at lag 0 shows the
    one-round lag), and per mixed kind its decode rows' share of the step under the log model (the prompt tokens at the
    window's prompt-only full-budget round cost per token; the rest of the step is the decode rows'). split_extend:
    mixed kinds are also split by whether every rank extends (round_kind '-xall' / '-xpart'). spans: OTLP span
    records (scheduled, prompt, cached) to assign each prefilled request to the round that took its first chunk (the
    last round dispatched at or before its `scheduled` event, or the next non-decode round); finished: request_lines finished events (prompt and cached tokens of the window, by class
    only). kinds_from: another result's kind names, to give this window's shares of them (a cross-check)."""
    rounds = [r for r in step_rounds(events, window, tol_s, lag, verify_rows, max_context_age_s) if r["ms"] is not None]
    span_s = window[1] - window[0]
    ranks = sorted({k for r in rounds for k in r["ranks"]})
    for r in rounds:
        r["joint"] = joint_class(r["ranks"])
        r["kind"] = round_kind(r, decode_edges, mix_edges, stall_ms, len(ranks) if split_extend else None)
    req_by_round = collections.defaultdict(list)
    if spans is not None:
        starts = [r["ts"] for r in rounds]
        for t, p, c in spans:
            # a span's `scheduled` follows the dispatch of the round that takes its first chunk (by under a
            # millisecond at DP8 C=1024): the last round dispatched at or before it, else the next non-decode one
            k = max(bisect.bisect_right(starts, t) - 1, 0)
            while k < len(rounds) and rounds[k]["joint"] == "decode":
                k += 1
            if k < len(rounds):
                req_by_round[k].append({"prompt_tokens": p, "cached_tokens": c})
    by_kind = collections.defaultdict(list); req_kind = collections.defaultdict(list)
    for i, r in enumerate(rounds):
        by_kind[r["kind"]].append(r); req_kind[r["kind"]] += req_by_round.get(i, [])
    kinds = {k: step_kind_summary(v, span_s, verify_rows, req_kind[k] if spans is not None else None, len(ranks))
             for k, v in by_kind.items()}
    for k, v in kinds.items():
        v["class"] = "stall" if k == "stall" else ("mixed" if k.startswith("mix-") else
                                                    "decode" if k.startswith("dec-") else "prefill")
    # classes, jointly and per rank by the rank's own line
    classes = {}
    for c in ("prefill", "mixed", "decode", "stall"):
        idx = [i for i, r in enumerate(rounds) if (r["kind"] == "stall") == (c == "stall")
               and (c == "stall" or r["joint"] == c)]
        classes[c] = step_kind_summary([rounds[i] for i in idx], span_s, verify_rows,
                                       [q for i in idx for q in req_by_round.get(i, [])]
                                       if spans is not None else None) if idx else {"rounds": 0, "share_of_rank_time": 0.0}
    per_rank = {}
    for rk in ranks:
        t = collections.Counter(); n = collections.Counter()
        for r in rounds:
            x = r["ranks"].get(rk); c = "stall" if r["kind"] == "stall" else (x["class"] if x else "no line")
            t[c] += r["ms"] / 1e3; n[c] += 1
        per_rank[str(rk)] = {c: {"rounds": n[c], "share_of_rank_time": t[c] / span_s} for c in sorted(t)}
    # the smallest set of kinds covering the rank time
    order = sorted((k for k in kinds if k != "stall"), key=lambda k: -kinds[k]["share_of_rank_time"])
    chosen, cov = [], 0.0
    for k in order:
        if cov >= coverage:
            break
        chosen.append(k); cov += kinds[k]["share_of_rank_time"]
    # lockstep
    same = [r for r in rounds if len({x["class"] for x in r["ranks"].values()}) == 1]
    lockstep = {"ranks": len(ranks), "rounds": len(rounds),
                "ranks_with_line": dict(sorted(collections.Counter(len(r["ranks"]) for r in rounds).items())),
                "rounds_all_lines_same_class": len(same),
                "time_share_all_lines_same_class": sum(r["ms"] for r in same) / max(sum(r["ms"] for r in rounds), 1e-9),
                "rank_rounds_class_differs_from_joint": sum(1 for r in rounds for x in r["ranks"].values()
                                                            if x["class"] != r["joint"]),
                "dispatch_spread_ms": _dist([r["spread_ms"] for r in rounds if len(r["ranks"]) > 1]),
                "compositions": dict(collections.Counter(
                    "".join(sorted(x["class"][0].upper() for x in r["ranks"].values())) for r in rounds).most_common(12))}
    # stability over thirds of the window
    thirds = []
    for q in range(3):
        a, b = window[0] + q * span_s / 3, window[0] + (q + 1) * span_s / 3
        rs = [r for r in rounds if a <= r["ts"] < b]; s3 = span_s / 3
        thirds.append({"start": a, "end": b, "rounds": len(rs),
                       "class_share": {c: sum(r["ms"] for r in rs if (r["kind"] == "stall" if c == "stall" else
                                                                   r["kind"] != "stall" and r["joint"] == c)) / 1e3 / s3
                                       for c in ("prefill", "mixed", "decode", "stall")},
                       "kind_share": {k: sum(r["ms"] for r in rs if r["kind"] == k) / 1e3 / s3 for k in chosen},
                       "kind_step_ms_median": {k: percentile([r["ms"] for r in rs if r["kind"] == k], .5) for k in chosen}})
    # the one-round lag: the gap after the first mixed round that follows a decode round
    allr = step_rounds(events, window, tol_s, 0, verify_rows, max_context_age_s)
    g0, g1 = [], []
    for i in range(1, len(allr) - 2):
        if joint_class(allr[i]["ranks"]) == "mixed" and joint_class(allr[i - 1]["ranks"]) == "decode" \
                and joint_class(allr[i + 1]["ranks"]) == "mixed" and allr[i]["ms"] and allr[i + 1]["ms"]:
            g0.append(allr[i]["ms"]); g1.append(allr[i + 1]["ms"])
    lag_check = {"first_mixed_after_decode_n": len(g0), "gap_after_own_line_ms_median": percentile(g0, .5),
                 "gap_after_next_line_ms_median": percentile(g1, .5),
                 "decode_class_share_at_lag0": sum(r["ms"] for r in allr if r["ms"] and r["ms"] <= stall_ms
                                                   and joint_class(r["ranks"]) == "decode") / 1e3 / span_s,
                 "mixed_class_share_at_lag0": sum(r["ms"] for r in allr if r["ms"] and r["ms"] <= stall_ms
                                                  and joint_class(r["ranks"]) == "mixed") / 1e3 / span_s}
    # log model of a mixed round's decode-row part: the prompt tokens cost what a prompt-only full-budget round costs
    budget = max((x["new_token"] for r in rounds for x in r["ranks"].values()), default=0)
    po = [r["ms"] for r in rounds if r["kind"] != "stall" and all(x["decode"] == 0 and x["class"] != "decode"
                                                                  for x in r["ranks"].values())
          and max(x["new_token"] for x in r["ranks"].values()) == budget]
    po_ms = percentile(po, .5) if len(po) >= 3 else None
    model = {"budget_tokens": budget, "prompt_only_full_budget_rounds": len(po), "prompt_only_round_ms_median": po_ms,
             "prompt_us_per_token": po_ms * 1e3 / budget if po_ms and budget else None}
    for k, v in kinds.items():
        if v["class"] == "mixed" and model["prompt_us_per_token"]:
            prompt_ms = v["prefill_tokens_per_step"]["median"] * model["prompt_us_per_token"] / 1e3
            v["decode_rows_share_of_step_log_model"] = max(0.0, 1.0 - prompt_ms / v["step_ms"]["median"])
    out = {"window": list(window), "window_utc": [dt.datetime.fromtimestamp(t, dt.timezone.utc).isoformat()
                                                  .replace("+00:00", "Z") for t in window],
           "span_s": span_s, "decode_log_interval": interval, "rounds_complete": interval == 1, "lag": lag,
           "tol_s": tol_s, "verify_rows": verify_rows, "stall_ms": stall_ms, "decode_edges": list(decode_edges),
           "mix_edges": list(mix_edges), "split_extend": bool(split_extend), "accounted_share": sum(r["ms"] for r in rounds) / 1e3 / span_s,
           "classes": classes, "per_rank": per_rank, "kinds": kinds, "chosen": chosen, "coverage": cov,
           "coverage_target": coverage, "lockstep": lockstep, "thirds": thirds, "lag_check": lag_check,
           "decode_rows_log_model": model}
    if finished is not None:
        fin = [e for e in finished if e.get("kind") == "finished" and e.get("ts") is not None
               and window[0] <= e["ts"] < window[1] and e.get("prompt_tokens")]
        p = sum(e["prompt_tokens"] for e in fin); c = sum(e.get("cached_tokens", 0) for e in fin)
        out["finished_requests"] = {"n": len(fin), "prompt_tokens": _dist([e["prompt_tokens"] for e in fin]),
                                    "prefix_hit_share": c / p if p else None}
    if shapes:
        out["shapes_rule"] = STEP_SHAPES_RULE
        out["shapes"] = {c: step_shapes([r for r in rounds if r["kind"] != "stall" and r["joint"] == c],
                                        row_edges=tuple(shape_row_edges or STEP_SHAPE_ROW_EDGES),
                                        prompt_edges=tuple(shape_prompt_edges or STEP_SHAPE_PROMPT_EDGES))
                         for c in ("decode", "mixed") if any(r["kind"] != "stall" and r["joint"] == c for r in rounds)}
    if kinds_from:
        out["shares_of_given_kinds"] = {k: kinds[k]["share_of_rank_time"] if k in kinds else 0.0 for k in kinds_from}
        out["step_ms_median_of_given_kinds"] = {k: kinds[k]["step_ms"]["median"] if k in kinds else None
                                                for k in kinds_from}
    return out


STEP_SHAPE_ROW_EDGES = (16, 32, 48, 64, 72, 80, 88, 96, 112, 128, 160)
STEP_SHAPE_CTX_EDGES = (32768, 65536, 98304, 131072, 163840, 196608, 262144, 393216, 524288)
STEP_SHAPE_PROMPT_EDGES = (2048, 4096, 8192, 12288, 16384, 20480, 24576, 28672, 32768)
STEP_SHAPE_QUANTILES = (.1, .25, .5, .75, .9, .99)
STEP_SHAPES_RULE = (
    "--step-kinds-shapes: per class (decode, mixed) the shapes each attention-DP rank's kernels see, weighted by time "
    "(each rank-round weighs its round's ms, so a rank's shape counts for as long as the round lasts): rows (the rank's "
    "decode requests; each feeds verify_rows query tokens), graph rows (the round's largest rank's rows: with "
    "--enable-dp-local-cuda-graph off every rank replays the graph of the DP maximum), context (the rank's Decode line "
    "avg_seq_len, the mean KV tokens of its requests; interpolated on a Prefill/Mix line), the rank's KV tokens (rows x "
    "context), and for mixed rounds the rank's prompt tokens, the round's largest rank's prompt tokens (one value a "
    "round, weighted by its ms) and #cached-token; each as weighted quantiles "
    "(STEP_SHAPE_QUANTILES), weighted mean and a histogram of time shares over bins (lower edge inclusive); and the joint "
    "rows x context histogram (time share per cell, largest first) from which representative (rows, context) shapes are "
    "read. Rank-rounds of a decode round with 0 rows (an idle rank) count in rows only. graph_rows_rounds_hist counts "
    "rounds instead (each round once, unweighted by its ms): the share of the class's rounds at each graph-rows bin, "
    "the weight of a per-round cost (ms a round) at that bin.")


def _wq(pairs, qs=STEP_SHAPE_QUANTILES):
    """Weighted quantiles of (value, weight) pairs: the smallest value whose cumulative weight reaches q."""
    pairs = sorted(p for p in pairs if p[0] is not None and p[1] > 0)
    tot = sum(w for _, w in pairs)
    if not tot:
        return {}
    out, acc, i = {}, 0.0, 0
    for q in qs:
        while i < len(pairs) and acc + pairs[i][1] < q * tot:
            acc += pairs[i][1]; i += 1
        out[f"p{round(q * 100):g}"] = pairs[min(i, len(pairs) - 1)][0]
    out["mean"] = sum(v * w for v, w in pairs) / tot
    out["max"] = pairs[-1][0]; out["min"] = pairs[0][0]
    return out


def _bin_label(v, edges):
    lo = 0
    for e in edges:
        if v < e:
            return f"[{lo},{e})"
        lo = e
    return f"[{lo},inf)"


def _whist(pairs, edges):
    tot = sum(w for v, w in pairs if v is not None)
    h = collections.OrderedDict((_bin_label(x, edges), 0.0) for x in (0,) + tuple(edges))
    for v, w in pairs:
        if v is not None:
            h[_bin_label(v, edges)] += w / tot if tot else 0.0
    return dict(h)


def step_shapes(rounds, row_edges=STEP_SHAPE_ROW_EDGES, ctx_edges=STEP_SHAPE_CTX_EDGES,
                prompt_edges=STEP_SHAPE_PROMPT_EDGES):
    """STEP_SHAPES_RULE over one class's rounds (step_rounds output with r['joint'])."""
    rows, graph, ctx, kv, prompt, cached, joint = [], [], [], [], [], [], collections.Counter()
    prompt_max, graph_rounds = [], []
    for r in rounds:
        w = r["ms"] / 1e3
        xs = list(r["ranks"].values())
        g = max((x["decode"] for x in xs), default=0)
        graph_rounds.append((g, 1.0))
        for x in xs:
            rows.append((x["decode"], w)); graph.append((g, w))
            if x["decode"] and x["context"] is not None:
                ctx.append((x["context"], w)); kv.append((x["decode"] * x["context"], w))
                joint[(_bin_label(x["decode"], row_edges), _bin_label(x["context"], ctx_edges))] += w
            if x["class"] != "decode":
                prompt.append((x["prompt_tokens"], w)); cached.append((x["cached_token"], w))
        if any(x["class"] != "decode" for x in xs):
            prompt_max.append((max(x["prompt_tokens"] for x in xs if x["class"] != "decode"), w))
    tot = sum(joint.values())
    out = {"rank_rounds": len(rows), "rows": _wq(rows), "rows_hist": _whist(rows, row_edges),
           "graph_rows": _wq(graph), "graph_rows_hist": _whist(graph, row_edges),
           "rounds": len(graph_rounds), "graph_rows_rounds_hist": _whist(graph_rounds, row_edges),
           "context": _wq(ctx), "context_hist": _whist(ctx, ctx_edges), "rank_kv_tokens": _wq(kv),
           "rows_x_context": [{"rows": a, "context": b, "share": v / tot} for (a, b), v in joint.most_common()]
           if tot else []}
    if prompt:
        out.update({"prompt_tokens": _wq(prompt), "prompt_tokens_hist": _whist(prompt, prompt_edges),
                    "prompt_tokens_max_rank": _wq(prompt_max),
                    "prompt_tokens_max_rank_hist": _whist(prompt_max, prompt_edges), "cached_tokens": _wq(cached)})
    return out


def step_shapes_markdown(label, shapes, verify_rows, top=12):
    def q(d, nd=0):
        return " / ".join(fmt(d.get(k), f".{nd}f") for k in ("p10", "p25", "p50", "p75", "p90", "p99", "mean", "max"))
    out = [f"#### {label}: shapes per attention-DP rank, weighted by time ({verify_rows} query tokens a decode row)", "",
           "| class | quantity | p10 / p25 / p50 / p75 / p90 / p99 / mean / max |", "|---|---|---|"]
    for c, s in shapes.items():
        for k, name in (("rows", "rows (decode requests) a rank"), ("graph_rows", "graph rows (DP max)"),
                        ("context", "context (avg KV tokens a row)"), ("rank_kv_tokens", "KV tokens a rank"),
                        ("prompt_tokens", "prompt tokens a rank"),
                        ("prompt_tokens_max_rank", "prompt tokens of the round's largest rank"),
                        ("cached_tokens", "#cached-token a rank")):
            if s.get(k):
                out.append(f"| {c} | {name} | {q(s[k])} |")
    for c, s in shapes.items():
        for k in ("rows_hist", "graph_rows_hist", "graph_rows_rounds_hist", "context_hist", "prompt_tokens_hist"):
            if s.get(k):
                share = "round share" if k == "graph_rows_rounds_hist" else "time share"
                out.append(f"\n{c} {k} ({share}): " + ", ".join(f"{b} {v:.3f}" for b, v in s[k].items() if v))
        if s.get("rows_x_context"):
            cum = 0.0; cells = []
            for x in s["rows_x_context"][:top]:
                cum += x["share"]; cells.append(f"rows {x['rows']} x ctx {x['context']}: {x['share']:.3f} (cum {cum:.3f})")
            out.append(f"\n{c} rows x context, largest cells: " + "; ".join(cells))
    return "\n".join(out) + "\n"


def _r(x, nd=1):
    return None if x is None else round(x, nd)


def step_kinds_spec(res, meta, trace=None, cross=None, finished_fallback=False, request_sample=0):
    """The step-proxy-spec/1 document (the interface a step proxy reads) from one step_kinds result: the chosen kinds
    with their shares and median shapes; meta gives engine, commit, configuration (name and SHA-256), layout, chunk,
    acceptance, verify rows and the sources; trace (trace_mix_split) and cross ({label: step_kinds result}) are added as
    extra keys (the kernel-traced split of a mixed step, other runs' shares of the same kinds). finished_fallback: a
    kind that lacks a value a proxy needs to drive it takes the window's finished requests' (res finished_requests,
    the log's request lines): a mixed or prefill kind without request spans its prompt length (median) and prefix hit
    share, a kind with decode requests but no Decode line to read a context from its decode context (their median
    prompt); each such kind names the source (prefill_prompt_source, decode_context_source). request_sample N: a mixed
    or prefill kind with request spans also lists prefill_request_sample, at most N of its prefilled requests' [prompt,
    cached] pairs in scheduling order (request_sample), which a proxy's stream draws from. A result split by extension
    (step_kinds split_extend) gives each mixed kind extend_ranks (the median count of extending ranks over its rounds),
    extend_ranks_rounds, extend_share_by_rank (per busiest-first position) and extend_by_rank (extend_by_rank: the
    extend_ranks positions that extend most often), which a proxy reads to put a prompt stream on those ranks only."""
    fin = res.get("finished_requests") if finished_fallback else None
    kinds = []
    for k in res["chosen"]:
        v = res["kinds"][k]; pre = v.get("prefilled_requests") or {}
        d = {"name": k, "type": v["class"],
             "share_of_rank_time": round(v["share_of_rank_time"], 4), "rounds_per_rank": v["rounds"],
             "decode_requests_per_rank": _r(v["decode_requests_per_rank"]["median"]),
             "decode_requests_per_rank_p10_p90": [_r(v["decode_requests_per_rank"]["p10"]),
                                                  _r(v["decode_requests_per_rank"]["p90"])],
             "decode_requests_max_rank": _r(v["decode_requests_max_rank"]["median"]),
             "decode_requests_by_rank": [float(_r(x)) for x in v.get("decode_requests_by_rank") or []],
             "decode_context_tokens": _r(v["decode_context_tokens"]["median"], 0),
             "decode_context_tokens_p10_p90": [_r(v["decode_context_tokens"]["p10"], 0),
                                               _r(v["decode_context_tokens"]["p90"], 0)],
             "verify_rows_per_rank": _r(v["verify_rows_per_rank"]["median"]),
             "prefill_tokens_per_step": _r(v["prefill_tokens_per_step"]["median"], 0) if v["class"] != "decode" else 0,
             "prefill_requests_per_step": _r(v["prefill_requests_per_step"]["median"]) if v["class"] != "decode" else 0,
             "prefill_prompt_tokens": _r((pre.get("prompt_tokens") or {}).get("median"), 0)
             if v["class"] != "decode" else 0,
             "prefill_prefix_hit_share": _r(pre.get("prefix_hit_share"), 4) if v["class"] != "decode" else None,
             "prefill_prefix_hit_share_batch_lines": _r(v["prefill_cached_share_batch_lines"], 4),
             "prefilled_requests": pre.get("n", 0),
             "measured_step_ms": {q: _r(v["step_ms"][q], 2) for q in ("p10", "median", "p90", "mean")}}
        if fin and fin.get("n"):
            med = _r(fin["prompt_tokens"]["median"], 0)
            if v["class"] != "decode" and d["prefill_prompt_tokens"] is None:
                d["prefill_prompt_tokens"] = med
                d["prefill_prefix_hit_share"] = _r(fin["prefix_hit_share"], 4)
                d["prefill_prompt_source"] = (f"the window's {fin['n']} finished requests (request lines; no request "
                                              "span assigned to the kind's rounds)")
            if d["decode_context_tokens"] is None and d["decode_requests_per_rank"]:
                d["decode_context_tokens"] = med
                d["decode_context_source"] = (f"the window's {fin['n']} finished requests' median prompt (no Decode "
                                              "line gives the kind's decode context)")
        if request_sample and v["class"] != "decode" and pre.get("sample"):
            smp = pre["sample"]
            stride = max(len(smp) / request_sample, 1.0)
            d["prefill_request_sample"] = [smp[int(i * stride)] for i in range(min(request_sample, len(smp)))]
        if v["class"] == "mixed":
            tm = trace_decode_share(trace, v["decode_requests_per_rank"]["median"],
                                    v["prefill_tokens_per_step"]["median"], res["verify_rows"])
            part = tm["share"] if tm else None
            log_model = v.get("decode_rows_share_of_step_log_model")
            d["decode_rows_share_of_step"] = _r(part if part is not None else log_model, 3)
            d["decode_rows_share_of_step_source"] = ("kernel trace, part model (trace_decode_share)" if part is not None
                                                     else "server log model (prompt at the prompt-only round's cost)")
            d["decode_rows_share_of_step_range"] = {
                "decode_row_kernels_only": _r(tm["decode_row_kernels_share"], 3) if tm else None,
                "trace_part_model": _r(part, 3), "log_model": _r(log_model, 3),
                "trace_attribution_upper": _r(trace["attribution_upper_share"], 3) if trace else None}
            if tm:
                d["decode_rows_part_ms_traced"] = {p: _r(x, 2) for p, x in tm["parts_ms"].items()}
            if res.get("split_extend") and v.get("extend_share_by_rank"):
                n = len(v["extend_share_by_rank"])
                e = int(round(v["extend_ranks"]["median"]))
                e = min(max(e, 1), n - 1) if k.endswith("-xpart") else min(max(e, 1), n)
                d["extend_ranks"] = e
                d["extend_ranks_rounds"] = {str(c): x for c, x in v["extend_ranks_rounds"].items()}
                d["extend_share_by_rank"] = [_r(x, 4) for x in v["extend_share_by_rank"]]
                d["extend_by_rank"] = extend_by_rank(v["extend_share_by_rank"], e)
        if cross:
            d["cross_check_share"] = {lb: _r(c["shares_of_given_kinds"].get(k), 4) for lb, c in cross.items()}
            d["cross_check_step_ms_median"] = {lb: _r(c["step_ms_median_of_given_kinds"].get(k), 2)
                                               for lb, c in cross.items()}
        kinds.append(d)
    lk = res["lockstep"]
    spec = {"schema": "step-proxy-spec/1", **{k: meta[k] for k in ("engine", "commit", "configuration",
                                                                   "configuration_sha256", "layout")},
            "chunk_tokens": meta["chunk_tokens"], "acceptance_forced": meta["acceptance_forced"],
            "verify_rows_per_request": res["verify_rows"], "sources": meta["sources"],
            "coverage": round(res["coverage"], 4),
            "lockstep": (f"all {lk['ranks']} ranks dispatch every round together (median spread "
                         f"{lk['dispatch_spread_ms']['median']:.2f} ms) and are in the same class in "
                         f"{lk['rounds_all_lines_same_class']} of {lk['rounds']} rounds "
                         f"({100 * lk['time_share_all_lines_same_class']:.1f} % of the time): a kind is a round of all "
                         "ranks at once, its time set by the slowest rank"),
            "kinds": kinds,
            "decode_composition_rule": ("a kind's decode_requests_by_rank is its rounds' decode requests per rank, "
                                        "busiest first (per position the median over the kind's rounds of the i-th "
                                        "largest rank's, a rank without a line 0): a lockstep round lasts as long as "
                                        "its busiest rank, so a proxy puts entry i on rank i; decode_requests_per_rank "
                                        "is the median over all rank-rounds"),
            "round_time_rule": (f"gap between the dispatches of rounds i+{res['lag']} and i+{res['lag'] + 1} (TokenSpeed "
                                "logs a round at dispatch; its overlap scheduler dispatches round i+1 after round i-1's "
                                "results, so this gap is round i's GPU time)"),
            "stall_share": round(res["classes"]["stall"]["share_of_rank_time"], 4),
            "class_share": {c: round(res["classes"][c]["share_of_rank_time"], 4) for c in res["classes"]},
            "decode_rows_log_model": res["decode_rows_log_model"]}
    if meta.get("recipe_env"):
        # the recipe variables the source run set beyond its configuration's, right after the configuration
        spec = {k2: v2 for k, v in spec.items()
                for k2, v2 in ([(k, v)] + ([("recipe_env", dict(meta["recipe_env"]))]
                                           if k == "configuration_sha256" else []))}
    if res.get("split_extend"):
        spec["extend_rule"] = ("a mixed kind's extend_by_rank marks, busiest first as decode_requests_by_rank, the "
                               "ranks that carry prompt tokens (1) and those that only decode (0): the extend_ranks "
                               "positions that extended most often in the kind's rounds (extend_share_by_rank), "
                               "extend_ranks the median count of extending ranks; '-xall' kinds extend on every rank, "
                               "'-xpart' kinds on fewer")
    if trace:
        spec["trace_mix_split"] = trace
    return spec


def step_kinds_markdown(label, res):
    out = [f"### {label}: window {res['window_utc'][0]} - {res['window_utc'][1]} ({res['span_s']:.2f} s), "
           f"decode log interval {res['decode_log_interval']}, lag {res['lag']}, accounted {res['accounted_share']:.4f}",
           "", "| class | rounds | share | step ms p10 / median / p90 / mean | decode req per rank med [p10, p90] | "
           "context med | prompt tok per rank-step med | prefill req per step med | prefill prompt med | hit share | "
           "running / queue per rank med |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    def row(name, v):
        if not v.get("rounds"):
            return f"| {name} | 0 | 0 | | | | | | | | |"
        s = v["step_ms"]; d = v["decode_requests_per_rank"]; pr = v.get("prefilled_requests") or {}
        return (f"| {name} | {v['rounds']} | {v['share_of_rank_time']:.4f} | {s['p10']:.1f} / {s['median']:.1f} / "
                f"{s['p90']:.1f} / {s['mean']:.1f} | {d['median']:.0f} [{d['p10']:.0f}, {d['p90']:.0f}] | "
                f"{fmt(v['decode_context_tokens']['median'], '.0f')} | {fmt(v['prefill_tokens_per_step']['median'], '.0f')} | "
                f"{fmt(v['prefill_requests_per_step']['median'], '.0f')} | "
                f"{fmt((pr.get('prompt_tokens') or {}).get('median'), '.0f')} | {fmt(pr.get('prefix_hit_share'), '.4f')} | "
                f"{fmt(v['running_per_rank']['median'], '.0f')} / {fmt(v['queue_per_rank']['median'], '.0f')} |")
    for c, v in res["classes"].items():
        out.append(row(c, v))
    out += ["", f"Kinds (chosen: {len(res['chosen'])}, coverage {res['coverage']:.4f}):", "",
            out[2].replace("| class |", "| kind |") + " decode-row share (log model) |", out[3] + "---|"]
    for k in sorted(res["kinds"], key=lambda k: -res["kinds"][k]["share_of_rank_time"]):
        v = res["kinds"][k]
        out.append(row(("**" + k + "**") if k in res["chosen"] else k, v)
                   + f" {fmt(v.get('decode_rows_share_of_step_log_model'), '.3f')} |")
    if res.get("split_extend"):
        out += ["", "Extending ranks per chosen mixed kind (median count; rounds per count; share of rounds each "
                "busiest-first position extends):", ""]
        for k in res["chosen"]:
            v = res["kinds"][k]
            if v["class"] == "mixed":
                out.append(f"- {k}: {fmt(v['extend_ranks']['median'], '.0f')}; {v['extend_ranks_rounds']}; "
                           + ", ".join(f"{x:.3f}" for x in v["extend_share_by_rank"]))
    if not res["rounds_complete"]:
        out += ["", "Decode log interval above 1: a logged round's gap can hold unlogged decode-only rounds; rounds x "
                "median step per class: " + ", ".join(f"{c} {v.get('share_rounds_x_median', 0.0):.4f}"
                                                      for c, v in res["classes"].items())]
    lk = res["lockstep"]
    out += ["", f"Lockstep: {lk['rounds_all_lines_same_class']} of {lk['rounds']} rounds have every line in one class "
            f"({lk['time_share_all_lines_same_class']:.4f} of the time); ranks with a line {lk['ranks_with_line']}; "
            f"dispatch spread ms median {fmt(lk['dispatch_spread_ms']['median'], '.2f')} p90 "
            f"{fmt(lk['dispatch_spread_ms']['p90'], '.2f')}; compositions {lk['compositions']}",
            f"Lag check: {json.dumps(res['lag_check'])}",
            f"Decode-row log model: {json.dumps(res['decode_rows_log_model'])}", "",
            "| third | rounds | " + " | ".join(c for c in ("prefill", "mixed", "decode", "stall")) + " | "
            + " | ".join(res["chosen"]) + " |", "|---" * (6 + len(res["chosen"])) + "|"]
    for i, t in enumerate(res["thirds"]):
        out.append(f"| {i + 1} | {t['rounds']} | " + " | ".join(f"{t['class_share'][c]:.4f}" for c in
                                                                ("prefill", "mixed", "decode", "stall"))
                   + " | " + " | ".join(f"{t['kind_share'][k]:.4f} ({fmt(t['kind_step_ms_median'][k], '.1f')} ms)"
                                        for k in res["chosen"]) + " |")
    out += ["", "| rank | " + " | ".join(("prefill", "mixed", "decode", "no line", "stall")) + " |", "|---" * 6 + "|"]
    for rk, v in res["per_rank"].items():
        out.append(f"| {rk} | " + " | ".join(f"{v[c]['share_of_rank_time']:.4f} ({v[c]['rounds']})" if c in v else "0"
                                             for c in ("prefill", "mixed", "decode", "no line", "stall")) + " |")
    if res.get("finished_requests"):
        f = res["finished_requests"]
        out.append(f"\nFinished requests in the window: {f['n']}, prompt median {fmt(f['prompt_tokens']['median'], '.0f')}, "
                   f"prefix hit share {fmt(f['prefix_hit_share'], '.4f')}")
    return "\n".join(out) + "\n"


def main_step_kinds(a, ap):
    """--step-kinds: step_kinds per --log over its window; the first --log's kinds, the others' shares of them, and
    with --step-kinds-spec the step-proxy-spec/1 document."""
    if not a.log or len(a.window_from_aiperf or a.window) < len(a.log):
        ap.error("--step-kinds needs, per --log, --window-from-aiperf or --window")
    if a.window and a.window_from_aiperf:
        ap.error("give --window or --window-from-aiperf, not both")
    if a.step_kinds_spec and not (a.spec_commit and a.spec_configuration and a.spec_chunk_tokens
                                  and a.spec_acceptance and len(a.spec_point) >= 1):
        ap.error("--step-kinds-spec needs --spec-commit, --spec-configuration, --spec-chunk-tokens, --spec-acceptance "
                 "and --spec-point (one per --log)")
    from batch_log import request_lines
    interval = a.decode_log_interval or 1
    edges = lambda s: tuple(int(x) for x in s.split(","))
    results, labels = [], []
    for i, lg in enumerate(a.log):
        win = (aiperf_window(a.window_from_aiperf[i]) if a.window_from_aiperf else explicit_window(a.window[i], ap))
        with open(lg, errors="replace") as fh:
            events = parse_lines(fh)
        with open(lg, errors="replace") as fh:
            finished = request_lines(fh)
        spans = _span_requests(a.step_kinds_spans[i], win) if i < len(a.step_kinds_spans) else None
        res = step_kinds(events, win, a.step_kinds_tol_s, a.step_kinds_lag, a.verify_rows,
                         edges(a.step_kinds_decode_edges), edges(a.step_kinds_mix_edges), a.step_kinds_stall_ms,
                         a.step_kinds_coverage, spans, finished, interval,
                         kinds_from=results[0]["chosen"] if results else None,
                         max_context_age_s=a.step_kinds_context_age_s, split_extend=a.step_kinds_split_extend,
                         shapes=a.step_kinds_shapes,
                         shape_row_edges=edges(a.step_kinds_shapes_row_edges) if a.step_kinds_shapes_row_edges else None,
                         shape_prompt_edges=(edges(a.step_kinds_shapes_prompt_edges)
                                             if a.step_kinds_shapes_prompt_edges else None))
        res["log"] = lg; res["log_sha256"] = sha256(lg)
        if interval > 1:
            print(f"WARNING: {os.path.basename(lg)}: --decode-log-interval {interval}: decode-only rounds between "
                  "Decode lines are not logged, so a logged round's gap can hold them (mixed time is an upper bound, "
                  "decode-only rounds are undercounted)", file=sys.stderr)
        results.append(res); labels.append(a.label[i] if i < len(a.label) else os.path.basename(os.path.dirname(lg)))
    trace = trace_mix_split(a.step_kinds_trace) if a.step_kinds_trace else None
    for lb, res in zip(labels, results):
        print(step_kinds_markdown(lb, res), end="")
        if res.get("shapes"):
            print("\n" + step_shapes_markdown(lb, res["shapes"], res["verify_rows"]), end="")
        if res.get("shares_of_given_kinds"):
            print(f"{lb}: shares of {labels[0]}'s kinds {json.dumps({k: round(v, 4) for k, v in res['shares_of_given_kinds'].items()})}")
            print(f"{lb}: step ms median of {labels[0]}'s kinds "
                  f"{json.dumps({k: _r(v, 1) for k, v in res['step_ms_median_of_given_kinds'].items()})}")
    if trace:
        print("Trace split of the prefill-carrying step:", json.dumps(trace))
    if a.out_json:
        json.dump({"labels": labels, "runs": results, "trace_mix_split": trace}, open(a.out_json, "w"), indent=1)
    if a.step_kinds_spec:
        sources = []
        for i, x in enumerate(a.spec_point):
            name, path = split_spec(x, "--spec-point")
            res = results[i]
            sources.append({"point": name, "sha256sums_sha256": sha256(path), "window_utc": res["window_utc"],
                            "decode_log_interval": res["decode_log_interval"], "log_sha256": res["log_sha256"],
                            "role": "kinds" if i == 0 else "cross-check"})
        layout = {k: int(v) for k, v in (p.split("=") for p in a.spec_layout.split(","))}
        meta = {"engine": a.spec_engine, "commit": a.spec_commit,
                "configuration": os.path.basename(a.spec_configuration),
                "configuration_sha256": sha256(a.spec_configuration), "layout": layout,
                "chunk_tokens": a.spec_chunk_tokens, "acceptance_forced": a.spec_acceptance, "sources": sources}
        if a.spec_recipe_env:
            import re
            env = {}
            for x in a.spec_recipe_env:
                k, eq, v = x.partition("=")
                if not eq or not re.fullmatch(r"RECIPE_[A-Z0-9_]+", k):
                    ap.error(f"--spec-recipe-env {x!r}: expected RECIPE_X=V")
                env[k] = v
            meta["recipe_env"] = env
        spec = step_kinds_spec(results[0], meta, trace, dict(zip(labels[1:], results[1:])) or None,
                               a.step_kinds_finished_fallback, a.step_kinds_request_sample)
        # a mixed or prefill kind without a prompt length is a spec step_proxy.py cannot plan (its PROMPT_RULE)
        from step_proxy import PROMPT_RULE, kinds_without_prompt
        missing = kinds_without_prompt(spec)
        if missing:
            ap.error(f"--step-kinds-spec: kinds {missing} have no prefill_prompt_tokens or prefill_prefix_hit_share "
                     f"(no request span{'' if a.step_kinds_finished_fallback else ' and no fallback'}"
                     f"{', and the window has no finished request' if a.step_kinds_finished_fallback else ''}); "
                     f"{PROMPT_RULE}; nothing written")
        with open(a.step_kinds_spec, "w") as fh:
            json.dump(spec, fh, indent=1)
            fh.write("\n")
        print(f"wrote {a.step_kinds_spec} sha256 {sha256(a.step_kinds_spec)}")


def explicit_window(text, ap):
    """--window START,END as (t0, t1) epoch seconds (times as batch_log.parse_time reads them); START < END."""
    from batch_log import parse_time
    start, sep, end = text.partition(",")
    try:
        t0, t1 = parse_time(start.strip()), parse_time(end.strip())
    except ValueError:
        t0 = t1 = None
    if not sep or t0 is None or not t0 < t1:
        ap.error(f"--window {text!r}: expected START,END, two ISO 8601 times with START before END")
    return t0, t1


def split_spec(spec, flag):
    name, sep, value = spec.partition("=")
    if not sep or not name or not value:
        raise SystemExit(f"{flag} {spec!r}: expected NAME=VALUE")
    return name, value


def main_predict(a):
    runs = {}
    for spec in a.runs:
        cfg, path = split_spec(spec, "--runs")
        runs.setdefault(cfg, []).extend(json.load(open(path)))
    prefill = dict(split_spec(x, "--prefill") for x in a.prefill)
    tpots = []
    for spec in a.tpot:
        name, rest = split_spec(spec, "--tpot")
        cfg, sep, ms = rest.partition(":")
        if not sep:
            raise SystemExit(f"--tpot {spec!r}: expected NAME=CFG:MS or NAME=CFG:CSV@POINT")
        tpots.append((name, cfg, tpot_ms(ms)))
    acceptance = {k: float(v) for k, v in (split_spec(x, "--acceptance") for x in a.acceptance)}
    res = predict(runs, prefill, tpots, acceptance, a.requests, a.prompt_tokens, a.output_tokens,
                  a.concurrency, a.decode_log_interval)
    if a.out_json:
        json.dump(res, open(a.out_json, "w"), indent=1)
    print(predict_markdown(res), end="")


def engine_run(a, i, lg, win):
    """--engine sglang|vllm: one run's breakdown from engine_logs (module engine_logs.py docstring), with the
    Prometheus parts (--server-metrics / --metrics-snapshot) and per part how the engine's records give it."""
    import engine_logs as EL
    off = EL.utc_offset_s(a.log_utc_offset)
    norm = None
    if i < len(a.server_metrics):
        norm = EL.read_aiperf_server_metrics(a.server_metrics[i], a.metrics_endpoint)
    elif i < len(a.metrics_snapshot):
        first, _, last = a.metrics_snapshot[i].partition(",")
        norm = EL.prom_snapshot_pair(open(first).read(), open(last).read())
    sources = [{"part": x["part"], "source": x[a.engine]} for x in EL.parts_table()]
    if a.engine == "atom":
        date = dt.date.fromisoformat(a.log_date) if a.log_date else None
        r = EL.atom_decompose(lg, win, norm, date, off)
        r.update({"parts": sources, "setting_for_missing": EL.SETTINGS["atom"],
                  "label": a.label[i] if i < len(a.label) else os.path.basename(lg)})
        return r
    parts = EL.metric_parts(norm, a.engine) if norm else None
    if a.engine == "vllm":
        r = EL.vllm_decompose(lg, win, parts, a.log_year, off)
        if norm and norm.get("source") == "aiperf server_metrics_export.json":
            r["dp_balance"] = EL.vllm_dp_balance(norm)
        r.update({"server_metrics": parts, "parts": sources, "setting_for_missing": EL.SETTINGS["vllm"],
                  "label": a.label[i] if i < len(a.label) else os.path.basename(lg)})
        if i < len(a.vllm_step_log):
            r["vllm_steps"] = vllm_step_parts(a.vllm_step_log[i], win)
        return r
    quality = {}
    with open(lg, errors="replace") as fh:
        evs = EL.parse_sglang_lines(fh, off, a.decode_log_interval, quality)
    r = decompose(lg, a.prompt_tokens, window=win, decode_log_interval=a.decode_log_interval, events=evs,
                  count_rule="sglang")
    r.update({"engine": "sglang", "time_refinement": quality, "server_metrics": parts, "parts": sources,
              "setting_for_missing": EL.SETTINGS["sglang"], "_events": evs})
    if parts:  # the log's split beside the scheduler's own counters (AIPerf's metrics phase, close to the window)
        r["metrics_check"] = {}
        for k, x in r["ranks"].items():
            m = parts["ranks"].get(k, {})
            r["metrics_check"][k] = {
                "log_prefill_lines": x["prefill_chunks"], "prom_prefill_rounds": m.get("prefill_rounds"),
                "log_decode_rounds (lines x interval)": x["decode_lines"] * a.decode_log_interval,
                "prom_decode_rounds": m.get("decode_rounds"),
                "log_prefill_plus_decode_s": x["prefill_time_s"] + x["decode_time_s"] + x.get("peer_wait_s", 0.0),
                "prom_forward_s": m.get("forward_s (run_batch + process_batch_result)"),
                "prom_scheduler_idle_s": m.get("scheduler_idle_s")}
    return r


def vllm_step_parts(path, win):
    """--vllm-step-log: batch_log.vllm_steps of the vllm-step lines in path over win (default the records' span)."""
    from batch_log import parse_vllm_steps, vllm_steps
    with open(path, errors="replace") as fh:
        steps, anchors, delayer = parse_vllm_steps(fh)
    if not steps:
        raise SystemExit(f"{path}: no vllm-step line (serve vLLM with the toolkit recipe's RECIPE_STEP_RECORD=on)")
    start, end = win or (min(x["start"] for x in steps), max(x["end"] for x in steps))
    res = vllm_steps(steps, delayer, start, end)
    res["path"], res["window_source"] = path, ("the run's window" if win else "the records' span")
    return res


def engine_summary_lines(r):
    """Short text of an --engine sglang|vllm|atom run: per rank the Prometheus parts and, for vLLM and ATOM, the log
    summary."""
    out = []
    if r["engine"] == "atom":
        out.append(f"== {r['label']} (atom) span {fmt(r['server_span_s'], '.2f')} s, {r['status_lines']} engine-status lines")
        for k, x in r["log_steps"]["ranks"].items():
            pf = x.get("per_forward") or {}
            out.append(f" log[engine {k}]: {x['lines']} lines ({x['mode']}), forwards {x.get('forwards')}, loop "
                       f"{fmt(x.get('loop_ms_mean'), '.2f')} ms, running med/max {x['running']['median']}/{x['running']['max']}"
                       + ("".join(f", {c} {pf[c]['forwards']} ({fmt((pf[c]['loop_ms'] or {}).get('mean'), '.2f')} ms)"
                                  for c in ("prompt", "decode_only", "empty")) if pf else ""))
        for k, x in r["ranks"].items():
            out.append(f" rank{k}: prompt forwards {x['prompt_forwards']} ({fmt(x['prompt_tokens_per_prompt_forward'], '.0f')} "
                       f"tok) decode forwards {x['decode_forwards']} ({fmt(x['decode_rows_per_decode_forward'], '.2f')} rows) "
                       f"real {x['real_forwards']} decode-only {x['decode_only_forwards']} mixed {x['mixed_forwards']} "
                       f"device {fmt(x['forward_device_s'], '.1f')} s, from lines {x['forwards_from_lines']} forwards "
                       f"({fmt(x['loop_ms_mean_from_lines'], '.2f')} ms), dummies {fmt(x['dummy_forwards_per_s_est'], '.2f')} a second")
        return "\n".join(out)
    if r["engine"] == "vllm":
        out.append(f"== {r['label']} (vllm) span {fmt(r['server_span_s'], '.2f')} s")
        for k, x in r["log_stats"].items():
            out.append(f" log[{k}]: {x['stats_lines']} stats lines every {fmt(x['line_interval_s'], '.0f')} s, running "
                       f"med/max {x['running']['median']}/{x['running']['max']}, waiting med/max {x['waiting']['median']}/"
                       f"{x['waiting']['max']}, KV used med/max {x['kv_used_pct']['median']}/{x['kv_used_pct']['max']} %, "
                       f"prefix hit mean {fmt(x['prefix_hit_pct_mean'], '.1f')} %, AL {fmt(x['spec']['mean_acceptance_length_drafted_weighted'], '.3f')}")
            h = x.get("hold")
            if h:
                out.append(f" log[{k}] prefill hold: {h['lines']} lines, t_dec ms mean/median/p10/p90 "
                           f"{fmt(h['t_dec_ms']['mean'], '.2f')}/{fmt(h['t_dec_ms']['median'], '.2f')}/"
                           f"{fmt(h['t_dec_ms']['p10'], '.2f')}/{fmt(h['t_dec_ms']['p90'], '.2f')} ({h['t_dec_lines']} lines), "
                           f"fit means F {fmt(h['f_ms_mean'], '.2f')} ms a {fmt(h['a_ms_ktok_mean'], '.2f')} ms/ktok b "
                           f"{fmt(h['b_ms_ktok_mean'], '.2f')} ms/ktok ({h['fit_lines']} lines), decisions "
                           + " ".join(f"{r}={n}" for r, n in h["reasons"].items()))
        for k, x in r["ranks"].items():
            q, pf, dc = x["queue_time_s"] or {}, x["request_prefill_time_s"] or {}, x["request_decode_time_s"] or {}
            out.append(f" rank{k}: prefill tokens {x['prefill_tokens']} cached {x['prefix_cached_tokens']} "
                       f"(share {fmt(x['prefix_cached_share'], '.4f')}) decode tokens {x['decode_tokens']} step records "
                       f"{x['step_records']} ({fmt(x['tokens_per_step_record'], '.0f')} tok, {fmt(None if x['mean_step_record_s'] is None else x['mean_step_record_s'] * 1e3, '.1f')} ms each) "
                       f"running avg/max {fmt(x['running_avg'], '.1f')}/{x['max_running']} queue avg/max {fmt(x['queue_avg'], '.1f')}/{x['max_queue']} "
                       f"queue time n/mean/p90 {q.get('count')}/{fmt(q.get('mean'), '.3f')}/{fmt(q.get('p90_estimate'), '.3f')} s "
                       f"request prefill sum/mean {fmt(pf.get('sum'), '.1f')}/{fmt(pf.get('mean'), '.3f')} s decode sum/mean "
                       f"{fmt(dc.get('sum'), '.1f')}/{fmt(dc.get('mean'), '.2f')} s AL {fmt(x['acceptance_length'], '.4f')}")
        po = r.get("pooled")
        if po:
            out.append(f" engines pooled (metrics phase {fmt(po['phase_s'], '.1f')} s): computed prompt tokens "
                       f"{po['prefill_tokens']}, decode tokens {po['decode_tokens']}, steps engine 0 {po['steps_engine0']} "
                       f"({fmt(po['steps_per_s_engine0'], '.3f')} a second; engines {po['steps_min']}-{po['steps_max']}), "
                       f"server TPOT mean {fmt(po['tpot_ms'], '.3f')} ms, ITL mean a chunk {fmt(po['itl_chunk_ms'], '.3f')} ms")
        b = r.get("dp_balance")
        if b:
            out.append(f" DP balance (1 s slices, {b['slices']}): decode rows a step mean {fmt(b['mean_rows_a_step'], '.2f')}, "
                       f"largest engine {fmt(b['max_engine_rows_a_step'], '.2f')} (x{fmt(b['max_over_mean'], '.3f')}, "
                       f"+{fmt(b['max_minus_mean_rows'], '.2f')} rows)")
        vs = r.get("vllm_steps")
        if vs:
            out.append(f" step records ({vs['window_source']}, {fmt(vs['seconds'], '.1f')} s): per engine prompt-step / "
                       "decode-only / dummy s, not in a step s, steps")
            for k, x in vs["ranks"].items():
                kd = x["kinds"]
                out.append(f" engine{k}: prompt {fmt(kd['prompt']['s'], '.1f')} s ({kd['prompt']['steps']} steps, "
                           f"mean {fmt(kd['prompt']['ms']['mean'], '.1f')} ms), decode-only {fmt(kd['decode_only']['s'], '.1f')} s "
                           f"({kd['decode_only']['steps']} steps, mean {fmt(kd['decode_only']['ms']['mean'], '.2f')} ms), "
                           f"dummy {fmt(kd['dummy']['s'], '.1f')} s ({kd['dummy']['steps']}), not in a step "
                           f"{fmt(x['not_in_a_step_s'], '.1f')} s")
        return "\n".join(out)
    for k, c in (r.get("metrics_check") or {}).items():
        out.append(" rank%s metrics check: " % k + ", ".join(f"{n}={fmt(v, '.1f') if isinstance(v, float) else v}"
                                                         for n, v in c.items()))
    for k, q in r["time_refinement"].items():
        out.append(f" rank{k} time refinement: {q['prefill_lines']} Prefill lines in {q['prefill_chains']} chain(s), "
                   f"widest offset {q['prefill_offset_width_max_s'] * 1e3:.1f} ms; {q['decode_lines']} Decode lines, "
                   f"{q['decode_estimated']} estimated (sum {q['decode_estimate_sum_s']:.1f} s against the stamps' "
                   f"{q['decode_stamp_span_s']:.0f} s), {q['decode_clamped']} clamped")
    return "\n".join(out)


def log_engine(log, year=None):
    """Which server wrote ``log``, by its batch lines: "tokenspeed", "sglang" (scheduler Prefill/Decode batch lines),
    "vllm" (periodic stats lines), "atom" (engine-status lines) or None (none of them). ``year`` completes vLLM's MM-DD stamps (the window's year;
    default this year, as engine_logs.vllm_decompose); a stamp that year cannot hold (02-29 outside a leap year) is
    still a vLLM line."""
    import engine_logs as EL
    with open(log, errors="replace") as fh:
        lines = fh.readlines()
    if any(e["kind"] in ("Prefill", "Mix", "Decode") for e in parse_lines(lines)):
        return "tokenspeed"
    if any(EL.SGL_RE.search(EL.ANSI.sub("", line)) for line in lines):
        return "sglang"
    year = year if year is not None else dt.datetime.now(dt.timezone.utc).year

    def vllm_line(line):
        try:
            return EL.parse_vllm_line(line, year) is not None
        except ValueError:  # the line matched; only its MM-DD has no date in `year`
            return True
    if any(vllm_line(line) for line in lines):
        return "vllm"
    if any(EL.ATOM_STATUS.search(line) for line in lines):
        return "atom"
    return None


def refuse_foreign_log(log, year=None):
    """--engine tokenspeed on a log with no TokenSpeed batch line: one line naming the engine it looks like (``year``
    as log_engine's)."""
    engine = log_engine(log, year)
    if engine == "tokenspeed":
        return
    hint = {"sglang": "it looks like an SGLang log (scheduler 'Prefill batch' / 'Decode batch' lines): give --engine "
                      "sglang --decode-log-interval N",
            "vllm": "it looks like a vLLM log (periodic stats lines): give --engine vllm (with --server-metrics)",
            "atom": "it looks like an ATOM log (engine-status lines): give --engine atom (with --server-metrics)"}
    raise SystemExit(f"e2e_decompose.py: --engine tokenspeed: {log} has no TokenSpeed batch line; "
                     + hint.get(engine, "no SGLang or vLLM batch/stats line either"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", action="extend", nargs="+", default=[], help="server log slice(s) (repeatable)")
    ap.add_argument("--evalscope", action="append", default=[], help="evalscope perf output dir per --log")
    ap.add_argument("--label", action="append", default=[])
    ap.add_argument("--benchmark-json", help="amd-tracking EvalScope matrix benchmark.json: slice the --server-log "
                    "per phase into --slices-dir and decompose every phase")
    ap.add_argument("--server-log", action="append", default=[], help="whole server log(s) for --benchmark-json")
    ap.add_argument("--slices-dir")
    ap.add_argument("--prompt-tokens", type=int, default=None,
                    help="request prompt length (default: the most common one >= 1000); with --predict, L")
    ap.add_argument("--decode-log-interval", type=int, help="rounds per Decode line, for per-round times")
    ap.add_argument("--prefill-rounds-from-lines", action="store_true",
                    help="TokenSpeed at --decode-log-interval 1: a Prefill/Mix round's time is the rank's gap after the "
                    "next line (the overlap scheduler's one-round lag), booked whole as prefill with its resident decode "
                    "rows (PREFILL_ROUNDS_FROM_LINES_RULE, as batch_log.py gate counts rounds), not the chunk median; "
                    "for gated windows where Prefill/Mix rounds rarely follow each other; also --step-table's prefill "
                    "rounds with decode resident")
    ap.add_argument("--markdown", action="store_true", help="also print one table row per run")
    ap.add_argument("--window-from-aiperf", action="append", default=[],
                    help="AIPerf profile_export.jsonl per --log: decompose only its profiling phase (first request start "
                         "to last request end) instead of the start/end rules (variable-length agentic runs)")
    ap.add_argument("--window", action="append", default=[], metavar="START,END",
                    help="per --log, in place of --window-from-aiperf: decompose only [START, END] (ISO 8601, UTC "
                         "without an offset), recorded as window_given")
    ap.add_argument("--step-table", action="store_true",
                    help="also give decode round time by running batch and context (needs --decode-log-interval)")
    ap.add_argument("--out-json")
    eg = ap.add_argument_group("reference engines (engine_logs.py)")
    eg.add_argument("--engine", choices=("tokenspeed", "sglang", "vllm", "atom"), default="tokenspeed",
                    help="the server whose log --log is (default tokenspeed). sglang: its scheduler batch "
                         "lines (needs --decode-log-interval, SGLang's default 40), same fields and modes; vllm: its "
                         "stats lines and, per DP rank, its Prometheus metrics (--server-metrics); atom: its "
                         "engine-status lines per DP engine (engine_logs.atom_steps) and, per DP rank, its atom: "
                         "histograms (--server-metrics; engine_logs.atom_step_makeup)")
    eg.add_argument("--log-date", metavar="YYYY-MM-DD",
                    help="--engine atom: the server's local date of the log's first '[atom HH:MM:SS]' line (default "
                         "the window start's)")
    eg.add_argument("--log-utc-offset", metavar="+HH:MM",
                    help="UTC offset of the reference engine's naive local log times (default the run record's time "
                         "zone, else this process's TZ)")
    ap.add_argument("--run-record", metavar="RUN_JSON",
                    help="manage_server.py run.json / server.json whose server_time_zone the --log local times use "
                         "(TokenSpeed's and the reference engines'; default: the one beside the first --log, when it "
                         "has one; --log-utc-offset overrides it)")
    eg.add_argument("--log-year", type=int, help="year of vLLM's MM-DD stamps (default the window's)")
    eg.add_argument("--server-metrics", action="append", default=[], metavar="SERVER_METRICS_EXPORT_JSON",
                    help="per --log: AIPerf's server_metrics_export.json (Prometheus scrapes over the profiling phase)")
    eg.add_argument("--metrics-snapshot", action="append", default=[], metavar="FIRST,LAST",
                    help="per --log: two Prometheus text snapshots of /metrics (window start, end) instead")
    eg.add_argument("--metrics-endpoint", help="substring of the scraped endpoint URL to read (default: engine_logs rule)")
    eg.add_argument("--vllm-step-log", action="append", default=[], metavar="SERVER_STDOUT_LOG",
                    help="per --log, --engine vllm: the server log holding vLLM's per-step records (the vllm-step lines "
                         "of a vLLM served with the toolkit recipe's RECIPE_STEP_RECORD=on, its server.stdout.log): "
                         "adds batch_log.vllm_steps over the run's window (default the records' span), per engine the "
                         "prompt-step (prefill-carrying), decode-only and dummy seconds and the time not in a step")
    eg.add_argument("--parts-table", action="store_true",
                    help="print which breakdown parts each engine's records give (exact / approximate / missing) and exit")
    ap.add_argument("--decode-contexts", metavar="PROFILE_EXPORT_JSONL",
                    help="the decode request-steps' context distribution of an AIPerf export (decode_context_quantiles): "
                    "JSON with its mean and percentiles and --decode-context-quantiles representative contexts")
    ap.add_argument("--decode-context-quantiles", type=int, default=0, metavar="N",
                    help="--decode-contexts: N representative contexts (weighted quantiles at (k + 0.5) / N)")
    ap.add_argument("--predict-intvty", action="store_true",
                    help="with --step-table: predict median and P90 interactivity from the step table and the "
                         "achieved acceptance (batch-1 step by context bucket, batch-2 term for decode overlap) over "
                         "the requests of --intvty-export (default: the run's --window-from-aiperf export), beside "
                         "the export's own ITL percentiles; prints the decode-token share by context")
    ap.add_argument("--intvty-export", action="append", default=[],
                    help="profile_export.jsonl whose requests --predict-intvty predicts, per --log (e.g. the full "
                         "run's export when --window-from-aiperf is a shortened one)")
    ap.add_argument("--samples", action="append", default=[], metavar="SAMPLES_JSONL",
                    help="amd-tracking gpu_admission.py samples.jsonl (repeatable: load window and measurement windows): "
                    "add gpu_activity (per GPU busy, own cu_occupancy, queues, SDMA delta) before, during and after "
                    "every prefill_to_decode_gap_s stall")
    ap.add_argument("--samples-window", type=float, default=2.0, help="seconds of the before/after windows (default 2)")
    ap.add_argument("--samples-margin", type=float, default=1.0,
                    help="seconds trimmed from each end of the stall window (default 1)")
    ac = ap.add_argument_group("--accept-split")
    ac.add_argument("--accept-split", action="append", default=[], metavar="LABEL=BENCHMARK_JSON",
                    help="split each run's latency gap to the first into TTFT and decode parts, and with "
                    "--accept-decompose, --decode-log-interval and per-request acceptance the decode part into step, "
                    "acceptance and other")
    ac.add_argument("--accept-decompose", action="append", default=[], metavar="LABEL=JSON")
    ac.add_argument("--accept-server-log", action="append", default=[], metavar="LABEL=LOG")
    ac.add_argument("--accept-requests", action="append", default=[], metavar="LABEL=JSONL")
    ap.add_argument("--gap-table", action="append", default=[], metavar="LABEL=JSON[,PRESSURE_JSON]",
                    help="instead of a decomposition: the gap table of one-run decompositions of this tool (any --engine) "
                    "at the same load, the first LABEL the reference; per part (time and window share per DP rank, "
                    "rounds, tokens, round ms, running batch, queue, KV use, prefix-cache share, acceptance) each "
                    "value and X / REF, decode step ms at matched running batch, each interval fit's decode round at "
                    "REF's median running batch, and the time part with the largest excess over REF; PRESSURE_JSON is "
                    "batch_log.py pressure --json of the same log and window (running batch, queue share, KV use)")
    ap.add_argument("--gap-acceptance", action="append", default=[], metavar="LABEL=A",
                    help="with --gap-table: LABEL's acceptance from another record, e.g. the server counters "
                    "(manage_server.py infx-acceptance), in place of the Decode lines' mean (acceptance_source)")
    ap.add_argument("--gap-generation", action="append", default=[], metavar="LABEL=AGGREGATE_JSON",
                    help="with --gap-table: LABEL's output tokens over the window from its InferenceX aggregate "
                    "(agentic-cN.json server_metrics.tokens.generation_total) for the rate parts; needed for a "
                    "TokenSpeed side at --decode-log-interval > 1, whose Decode lines carry only the decode-only "
                    "rounds' tokens (a vLLM or SGLang side has them from Prometheus)")
    ap.add_argument("--step-compare", action="append", default=[], metavar="LABEL=JSON",
                    help="instead of a decomposition, twice (A then B): two one-run decompositions of this tool with "
                    "--step-table compared bin by bin per round kind (decode, mix, mix-full-budget): median round ms "
                    "with counts and B / A, and per kind the median ratio over the matched bins")
    ap.add_argument("--step-compare-min-n", type=int, default=20, metavar="N",
                    help="rounds a bin needs on both sides to be matched (default 20)")
    ap.add_argument("--step-compare-pool-ranks", action="store_true",
                    help="pool each bin over DP ranks (n-weighted median of the ranks' medians) instead of per rank")
    ap.add_argument("--point-table", action="extend", nargs="+", default=[], metavar="JSON",
                    help="instead of a decomposition: per run of this tool's JSON(s), busiest rank's chunks x median "
                    "chunk ms, full-batch decode round ms (Decode-line gap / --decode-log-interval, upper median over "
                    "ranks) and max prefill_to_decode_gap_s over ranks")
    cm = ap.add_argument_group("--chunk-model")
    cm.add_argument("--chunk-model", action="store_true", help="chunk-time line fit (with its fixed share a/t(x) and [min, max] over repetitions) and chunk-size/placement what-ifs")
    cm.add_argument("--chunk-fit", action="append", default=[], metavar="NAME=JSON[,JSON]", help="fit a line from this tool's JSON(s); "
                    "reports fixed_share and the a, b and fixed-share [min, max] over repetition indexes (spread)")
    cm.add_argument("--chunk-line", action="append", default=[], metavar="NAME=A_MS:B_US", help="a stated line")
    cm.add_argument("--chunk-scenario", action="append", default=[], metavar="NAME=LINE:CHUNK:GROUPS[:DECODE]")
    cm.add_argument("--concurrency-list", help="comma-separated concurrencies for --chunk-model")
    pr = ap.add_argument_group("--predict")
    pr.add_argument("--predict", action="store_true", help="prediction and what-ifs instead of decomposition")
    pr.add_argument("--runs", action="append", default=[], help="CFG=JSON written by this tool (repeatable)")
    pr.add_argument("--prefill", action="append", default=[], help="NAME=run_evalscope_matrix.py --prefill-summary benchmark.json")
    pr.add_argument("--tpot", action="append", default=[], help="NAME=CFG:MS or NAME=CFG:CSV@POINT (report_retained_kv.py --repetitions-only table): decode time per output token")
    pr.add_argument("--acceptance", action="append", default=[], help="CFG=A: what-if acceptance")
    pr.add_argument("--requests", type=int)
    pr.add_argument("--output-tokens", type=int)
    pr.add_argument("--concurrency", type=int)
    sk = ap.add_argument_group("step kinds (--step-kinds)")
    sk.add_argument("--step-kinds", action="store_true",
                    help="classify every round of each --log's window (--window-from-aiperf / --window) into kinds of "
                         "attention-DP round with their share of rank time; the first --log's kinds are chosen, the "
                         "others give their shares of them (step_kinds)")
    sk.add_argument("--step-kinds-spans", action="append", default=[], metavar="OTLP_JSONL",
                    help="per --log: the run's OTLP request spans (otlp-traces.jsonl), for the prompt length and "
                         "prefix-cache share of the requests each kind prefilled")
    sk.add_argument("--step-kinds-lag", type=int, default=1, choices=(0, 1),
                    help="1 (default): a round's time is the gap after the next round's dispatch (the overlap "
                         "scheduler's one-round lag); 0: the gap after its own line (--step-table's convention)")
    sk.add_argument("--step-kinds-tol-s", type=float, default=0.02, help="ranks' lines of one round lie within this")
    sk.add_argument("--verify-rows", type=int, default=6,
                    help="rows per decoding request in a round (1 + speculative tokens; DSpark 5 -> 6)")
    sk.add_argument("--step-kinds-decode-edges", default=",".join(map(str, STEP_KIND_DECODE_EDGES)),
                    help="decode-only bins: padded graph batches (the server's --cudagraph-capture-sizes)")
    sk.add_argument("--step-kinds-mix-edges", default=",".join(map(str, STEP_KIND_MIX_EDGES)),
                    help="mixed bins: edges of the median decode requests per rank")
    sk.add_argument("--step-kinds-stall-ms", type=float, default=1000.0,
                    help="a round longer than this is a stall, not a step (no kind); at a large prefill chunk a "
                         "full-budget Mix round itself takes over 1 s, so set it above that")
    sk.add_argument("--step-kinds-context-age-s", type=float, default=300.0,
                    help="a Mix line's context comes from the rank's Decode lines no further than this away (else none)")
    sk.add_argument("--step-kinds-coverage", type=float, default=0.95, help="share of rank time the kinds cover")
    sk.add_argument("--step-kinds-split-extend", action="store_true",
                    help="also split mixed kinds by whether every rank extends ('-xall') or some only decode "
                         "('-xpart'); the spec's mixed kinds then carry extend_by_rank (step_kinds_spec)")
    sk.add_argument("--step-kinds-trace", metavar="TRACE_JSON",
                    help="kernel_components.py --trace JSON of a traced run of the same build and load: the split "
                         "of its prefill-carrying step into decode-row, prompt and shared kernels (trace_mix_split); "
                         "or a step-proxy spec whose trace_mix_split is reused as recorded")
    sk.add_argument("--step-kinds-shapes", action="store_true",
                    help="add per class the per-rank shapes weighted by time (rows, graph rows, context, KV tokens, "
                         "prompt and cached tokens: weighted quantiles, histograms, rows x context cells; "
                         "STEP_SHAPES_RULE)")
    sk.add_argument("--step-kinds-shapes-row-edges", metavar="E1,E2,...",
                    help="with --step-kinds-shapes: the rows and graph rows histograms' edges (requests a rank, "
                         "ascending; lower edge inclusive) in place of STEP_SHAPE_ROW_EDGES, e.g. bands around the "
                         "rows a kernel bench times (graph rows x verify rows = its GEMM M), so each timed shape's "
                         "share of the class's time is read directly")
    sk.add_argument("--step-kinds-shapes-prompt-edges", metavar="E1,E2,...",
                    help="with --step-kinds-shapes: the prompt tokens histograms' edges (prompt_tokens_hist and the "
                         "busiest rank's prompt_tokens_max_rank_hist; ascending, lower edge inclusive) in place of "
                         "STEP_SHAPE_PROMPT_EDGES, e.g. a kernel region's band (r3-scr7: 32401,32769), so its share of "
                         "the class's time is read directly instead of interpolated")
    sk.add_argument("--step-kinds-spec", metavar="OUT", help="write the step-proxy-spec/1 JSON of the first --log")
    sk.add_argument("--step-kinds-request-sample", type=int, default=0, metavar="N",
                    help="each spec kind with request spans lists up to N of its prefilled requests' [prompt, cached] "
                         "pairs in scheduling order (prefill_request_sample; at most 256), which step_proxy.py's stream "
                         "draws so prompt chunks run at the run's spread of positions (default 0: none)")
    sk.add_argument("--step-kinds-finished-fallback", action="store_true",
                    help="a spec kind without request spans takes its prompt length and prefix hit share, and one "
                         "without a decode context its context, from the window's finished requests (a run whose "
                         "Decode lines or spans are missing, such as a collapsed one that never decodes alone)")
    sk.add_argument("--spec-engine", default="tokenspeed")
    sk.add_argument("--spec-commit", help="40-hex commit of the build the runs served")
    sk.add_argument("--spec-configuration", metavar="FILE", help="the serving configuration file (name and SHA-256)")
    sk.add_argument("--spec-layout", default="dp=8,ep=8,gpus=8", metavar="dp=N,ep=N,gpus=N")
    sk.add_argument("--spec-chunk-tokens", type=int)
    sk.add_argument("--spec-acceptance", type=float, help="the forced acceptance length")
    sk.add_argument("--spec-recipe-env", action="append", default=[], metavar="RECIPE_X=V",
                    help="a recipe variable the first --log's run set beyond its configuration's (e.g. a gate turned "
                         "off by manage_server.py --recipe-env); recorded as the spec's recipe_env, which a proxy run "
                         "of the spec sets too")
    sk.add_argument("--spec-point", action="append", default=[], metavar="NAME=SHA256SUMS",
                    help="per --log: the kept point's name and its SHA256SUMS file (its SHA-256 is recorded)")
    a = ap.parse_args()
    if a.step_kinds_shapes_row_edges:
        if not a.step_kinds_shapes:
            ap.error("--step-kinds-shapes-row-edges needs --step-kinds-shapes")
        try:
            row_edges = [int(x) for x in a.step_kinds_shapes_row_edges.split(",")]
        except ValueError:
            ap.error("--step-kinds-shapes-row-edges: comma-separated integers")
        if not row_edges or any(x <= 0 for x in row_edges) or row_edges != sorted(set(row_edges)):
            ap.error("--step-kinds-shapes-row-edges: positive, strictly ascending integers")
    if a.step_kinds_shapes_prompt_edges:
        if not a.step_kinds_shapes:
            ap.error("--step-kinds-shapes-prompt-edges needs --step-kinds-shapes")
        try:
            prompt_edges = [int(x) for x in a.step_kinds_shapes_prompt_edges.split(",")]
        except ValueError:
            ap.error("--step-kinds-shapes-prompt-edges: comma-separated integers")
        if not prompt_edges or any(x <= 0 for x in prompt_edges) or prompt_edges != sorted(set(prompt_edges)):
            ap.error("--step-kinds-shapes-prompt-edges: positive, strictly ascending integers")
    from batch_log import apply_record_time_zone
    apply_record_time_zone(a, a.log or a.server_log)
    if a.decode_contexts:
        res = decode_context_quantiles(a.decode_contexts, a.decode_context_quantiles)
        if a.out_json:
            with open(a.out_json, "w") as fh:
                json.dump(res, fh, indent=1)
        print(json.dumps(res))
        return
    if a.parts_table:
        import engine_logs
        print(engine_logs.parts_markdown(), end="")
        return
    if a.step_kinds:
        main_step_kinds(a, ap)
        return
    if a.gap_table:
        specs = []
        for x in a.gap_table:
            label, paths = split_spec(x, "--gap-table")
            path, _, ppath = paths.partition(",")
            specs.append((label, path, ppath or None))
        gen = {}
        for x in a.gap_generation:
            label, path = split_spec(x, "--gap-generation")
            gen[label] = aggregate_generation_tokens(path)
        accept = {}
        for x in a.gap_acceptance:
            label, value = split_spec(x, "--gap-acceptance")
            try:
                accept[label] = float(value)
            except ValueError:
                ap.error(f"--gap-acceptance {x}: A is a number")
            if not accept[label] > 0:
                ap.error(f"--gap-acceptance {x}: A is positive")
        try:
            res = gap_table(specs, gen, accept)
        except ValueError as error:
            ap.error(str(error))
        if a.out_json:
            json.dump(res, open(a.out_json, "w"), indent=1)
        print(gap_table_markdown(res), end="")
        return
    if a.step_compare:
        try:
            res = step_compare([split_spec(x, "--step-compare") for x in a.step_compare], a.step_compare_min_n,
                               a.step_compare_pool_ranks)
        except ValueError as error:
            ap.error(str(error))
        if a.out_json:
            json.dump(res, open(a.out_json, "w"), indent=1)
        print(step_compare_markdown(res), end="")
        return
    if a.point_table:
        if not a.decode_log_interval:
            ap.error("--point-table needs --decode-log-interval")
        rows = point_table(a.point_table, a.decode_log_interval)
        if a.out_json:
            json.dump(rows, open(a.out_json, "w"), indent=1)
        print("\n".join(point_table_lines(rows)))
        return
    if a.accept_split:
        if a.accept_decompose and not a.decode_log_interval:
            ap.error("--accept-decompose needs --decode-log-interval")
        multi = lambda xs, flag: {k: [v] for k, v in (split_spec(x, flag) for x in xs)}
        res = accept_split([split_spec(x, "--accept-split") for x in a.accept_split],
                           dict(split_spec(x, "--accept-decompose") for x in a.accept_decompose),
                           a.decode_log_interval, multi(a.accept_server_log, "--accept-server-log"),
                           multi(a.accept_requests, "--accept-requests"),
                           [int(c) for c in a.concurrency_list.split(",")] if a.concurrency_list else None)
        if a.out_json:
            json.dump(res, open(a.out_json, "w"), indent=1)
        print(accept_split_markdown(res), end="")
        return
    if a.chunk_model:
        if not a.chunk_scenario or not a.prompt_tokens or not a.output_tokens or not a.concurrency_list:
            ap.error("--chunk-model needs --chunk-scenario, --prompt-tokens, --output-tokens and --concurrency-list")
        res = chunk_model([split_spec(x, "--chunk-fit") for x in a.chunk_fit],
                          [split_spec(x, "--chunk-line") for x in a.chunk_line],
                          [split_spec(x, "--chunk-scenario") for x in a.chunk_scenario],
                          [int(c) for c in a.concurrency_list.split(",")], a.prompt_tokens, a.output_tokens,
                          a.decode_log_interval)
        if a.out_json:
            json.dump(res, open(a.out_json, "w"), indent=1)
        print(chunk_model_markdown(res), end="")
        return
    if a.predict:
        missing = [f for f in ("runs", "prefill", "requests", "prompt_tokens", "output_tokens", "concurrency",
                               "decode_log_interval") if not getattr(a, f)]
        if missing:
            ap.error("--predict needs " + ", ".join("--" + f.replace("_", "-") for f in missing))
        main_predict(a)
        return
    if not a.out_json:
        ap.error("--out-json is required")
    if a.benchmark_json:
        if not a.server_log or not a.slices_dir:
            ap.error("--benchmark-json needs --server-log and --slices-dir")
        windows = phase_windows(a.benchmark_json)
        a.log = write_slices(a.server_log, windows, a.slices_dir)
        a.label = [w[0] for w in windows]
        a.evalscope = [w[1] for w in windows]
    if not a.log:
        ap.error("give --log or --benchmark-json")
    runs = []
    if a.step_table and not a.decode_log_interval:
        ap.error("--step-table needs --decode-log-interval")
    if a.predict_intvty and (not a.step_table or len(a.intvty_export or a.window_from_aiperf) < len(a.log)):
        ap.error("--predict-intvty needs --step-table and, per --log, --intvty-export or --window-from-aiperf")
    if a.engine == "tokenspeed" and (a.server_metrics or a.metrics_snapshot):
        ap.error("--server-metrics / --metrics-snapshot are read for --engine sglang, vllm or atom")
    if a.log_date and a.engine != "atom":
        ap.error("--log-date dates ATOM's '[atom HH:MM:SS]' lines (--engine atom)")
    if a.engine == "sglang" and not a.decode_log_interval:
        ap.error("--engine sglang needs --decode-log-interval (the server's --decode-log-interval; SGLang's default 40)")
    if a.vllm_step_log and a.engine != "vllm":
        ap.error("--vllm-step-log reads vLLM's per-step records (--engine vllm)")
    if a.engine in ("vllm", "atom") and (a.step_table or a.predict_intvty):
        ap.error(f"--engine {a.engine}: no per-round lines for --step-table / --predict-intvty")
    if a.window and a.window_from_aiperf:
        ap.error("give --window or --window-from-aiperf, not both")
    given = [explicit_window(w, ap) for w in a.window]
    if a.prefill_rounds_from_lines and a.engine != "tokenspeed":
        ap.error("--prefill-rounds-from-lines reads TokenSpeed's batch lines (--engine tokenspeed)")
    for i, lg in enumerate(a.log):
        win = aiperf_window(a.window_from_aiperf[i]) if i < len(a.window_from_aiperf) else None
        if i < len(given):
            win = given[i]
        if a.engine != "tokenspeed":
            r = engine_run(a, i, lg, win)
            if r["engine"] in ("vllm", "atom"):
                runs.append(r)
                continue
            evs = r.pop("_events")
        else:
            refuse_foreign_log(lg, a.log_year or (dt.datetime.fromtimestamp(win[0], dt.timezone.utc).year
                                                   if win else None))
            try:
                r = decompose(lg, a.prompt_tokens, window=win, decode_log_interval=a.decode_log_interval,
                              prefill_rounds_from_lines=a.prefill_rounds_from_lines)
            except ValueError as error:
                ap.error(f"--prefill-rounds-from-lines: {error}")
            evs = None
        for w in r["warnings"]:
            print(f"WARNING: {os.path.basename(lg)}: {w}", file=sys.stderr)
        if a.step_table:
            r["step_table"] = step_table(lg, a.decode_log_interval, win, events=evs,
                                         prefill_rounds_from_lines=a.prefill_rounds_from_lines)
        if a.predict_intvty:
            r["intvty_prediction"] = predict_intvty(r["step_table"], (a.intvty_export or a.window_from_aiperf)[i])
        r["label"] = a.label[i] if i < len(a.label) else os.path.basename(lg)
        if i < len(given):
            r["window_given"] = {"start_utc": a.window[i].split(",")[0], "end_utc": a.window[i].split(",")[1],
                                 "start": win[0], "end": win[1], "span_s": win[1] - win[0], "source": "--window"}
        if i < len(a.evalscope):
            es = evalscope(a.evalscope[i]); r["evalscope"] = es
            if es:
                n = es["Total Requests"]
                pred = r["sum"]["max_rank_prefill_plus_decode_plus_between_wave_idle_s"]
                busiest = busiest_rank(r["ranks"])[1]
                model = busiest["prefill_time_chunk_model_s"] + busiest["decode_time_s"] + busiest["idle_between_waves_s"]
                r["reconciliation"] = {
                    "busiest_rank_model_s (chunks x median chunk + decode + between-wave idle)": model,
                    "span_minus_model_s (prefill stalls/overheads)": r["server_span_s"] - model,
                    "req_per_s_model": n / model,
                    "evalscope_test_duration_s": es["Test Duration (s)"], "server_span_s": r["server_span_s"],
                    "client_minus_server_s": es["Test Duration (s)"] - r["server_span_s"],
                    "predicted_busiest_rank_prefill_plus_decode_plus_between_wave_idle_s": pred,
                    "predicted_minus_server_span_s": pred - r["server_span_s"],
                    "req_per_s_evalscope": es["Req Throughput (req/s)"],
                    "req_per_s_server_span": n / r["server_span_s"],
                    "req_per_s_predicted_busiest_rank": n / pred}
        runs.append(r)
    line_runs = [r for r in runs if r.get("engine") not in ("vllm", "atom")]  # runs with per-round lines
    if a.samples:
        attach_samples(line_runs, load_samples(a.samples), a.samples_window, a.samples_margin)
    json.dump(runs, open(a.out_json, "w"), indent=1, default=str)
    for r in runs:
        if r.get("engine") in ("vllm", "atom"):
            print(engine_summary_lines(r))
            continue
        print("==", r["label"], "span %.2f s" % r["server_span_s"], json.dumps(r.get("reconciliation"), default=str))
        if r.get("engine") == "sglang":
            print(engine_summary_lines(r))
        for k, x in r["ranks"].items():
            p2d = x["prefill_to_decode_gap_s"]
            print(f" rank{k}: req={x['requests_by_prefill_tokens']} chunks={x['prefill_chunks']} "
                  f"prefill={x['prefill_time_s']:.2f}s ({fmt(x['prefill_tok_per_s_while_prefilling'], '.0f')} tok/s, chunk med {x['chunk_time_s']['median']*1e3:.1f} ms over {x['chunk_time_s']['n']} gaps) "
                  f"decode={x['decode_time_s']:.2f}s ({fmt(x['decode_tok_per_s_while_decoding'], '.1f')} tok/s, logged {x['decode_tokens_logged']:.0f}/{x['decode_tokens_expected']}) "
                  f"idle={x['idle_s']:.2f}s (between waves {x['idle_between_waves_s']:.2f}) "
                  + (f"unattributed={x['unattributed_s']:.2f}s hidden-decode={x['prefill_gap_excess']['hidden_decode_s']:.2f}s "
                     if x.get('prefill_gap_excess') else "")
                  + (f"peer-wait={x['peer_wait_s']:.2f}s fit-residual={x['interval_fit_residual_s']:.2f}s "
                     if x.get('interval_fit') else "") + f"stalls={x['prefill_stalls']['n_gaps_gt_2x_median']}/{x['prefill_stalls']['excess_s']:.2f}s "
                  + (f"finish-split={x['finish_split_gaps']['n']} ({x['finish_split_gaps']['from_prefill']} from prefill) "
                     if x.get('finish_split_gaps') else "") + f"p2d={p2d['n']}/{fmt(p2d['median'], '.2f')}/{fmt(p2d['max'], '.2f')}s stalls {len(p2d['stalls'])} tail={x['tail_after_last_line_s']:.2f} lag0={x['first_line_lag_s']:.2f} end={x['estimated_rank_end_s']:.2f} bs={x['decode_batch_size_lines']}")
    for line in stall_activity_lines(line_runs):
        print(line)
    if a.markdown and line_runs:
        print(markdown(line_runs, a.decode_log_interval), end="")
    for r in runs:
        if "step_table" in r:
            print("== step table", r["label"], json.dumps(r["step_table"]["prefill_held"]))
            for k, x in r["step_table"]["ranks"].items():
                print(f" rank{k}: long clean gaps={x['long_clean_gaps']['n']} excess={x['long_clean_gaps']['excess_s']:.2f}s "
                      + " ".join(f"{g['end_utc']}/{g['gap_s']:.2f}s" for g in x['long_clean_gaps']['gaps']))
                print(f" rank{k}: prefill-held gaps={x['prefill_held_gaps']} "
                      f"prefill rounds with decode resident={x['prefill_rounds_with_decode_resident']}")
            print(step_markdown(r["step_table"]), end="")
    if a.predict_intvty:
        print("== interactivity prediction (--predict-intvty)")
        print(predict_intvty_markdown([(r["label"], r["intvty_prediction"]) for r in runs]), end="")


if __name__ == "__main__":
    main()


def journal_permissions(cache, data, *, limits, hold_us=None):
    """Align the final local permission bits with the fixed profile calendar. Keep empty plans unindexed."""
    if len(cache) != limits.ranks or data["engine"] != "T":
        raise ValueError("wrong cache layout")
    modes = [{} for _ in cache]
    groups = collections.Counter()
    local = [collections.Counter() for _ in cache]
    calendar = [{i: c for i, _, _, _, _, c in r["rounds"]} for r in data["ranks"]]
    below = all(rank.get("counts", {}).get("parents", 0) > 0
                and "max_active_bound" in rank["counts"] and not rank["counts"].get("possible_pressure")
                and rank["counts"]["max_active_bound"]*10 <= rank["counts"]["parents"]*9 for rank in cache)
    leader = {i: gate for i, gate, *_ in data["ranks"][0]["rounds"]}
    previous = last = anchor = None
    for peers in zip(*(rank["plans"] for rank in cache), strict=True):
        index = max(row[3] for row in peers)
        opened = any(row[0] for row in peers)
        demand = any(row[1] for row in peers)
        extends = any(row[4] for row in peers)
        if below and any(bool(a) != (opened and bool(p)) for a, p, *_ in peers):
            raise ValueError("final permission disagrees with fresh demand")
        closed = below and demand and not opened
        if not index:
            groups.update(unindexed=1, unindexed_open=int(opened), unindexed_pending=int(demand),
                          unindexed_closed=int(closed))
            previous, last, anchor = "idle", None, None
            continue
        if index in calendar[0]:
            groups.update(indexed=1, proven=int(opened), extended=int(extends), closed=int(closed),
                          unknown=int(not (opened or closed)), unknown_pending=int(not opened and demand and not closed),
                          after_idle=int(previous == "idle"), after_extend=int(previous == "extend"),
                          open_after_idle=int(opened and previous == "idle"),
                          open_after_extend=int(opened and previous == "extend"))
            # The leader samples before agreement. Agreement times are only a proxy.
            if hold_us is not None and previous == "decode" and last is not None and anchor is not None:
                point = "late" if last-anchor >= hold_us*1000 else "early"
                groups[point+("_open" if opened else "_closed" if closed else "_unknown")] += 1
            for d, (allow, pending, slots, dispatch, chunks) in enumerate(peers):
                if dispatch not in (0, index) or calendar[d][index] != chunks or (chunks and not allow):
                    raise ValueError("calendar differs from final plan")
                modes[d][index] = "group" if allow else "unknown"
                local[d].update(allowed=allow, allowed_empty=int(allow and not chunks),
                                local_veto=int(opened and not allow),
                                veto_demand=int(opened and not allow and pending > 0),
                                closed_demand=int(closed and pending > 0),
                                unknown_demand=int(not (opened or closed) and pending > 0),
                                no_slots=int(slots == 0), pending=int(pending > 0))
        last = leader.get(index)
        if extends:
            anchor = last
        previous = "extend" if extends else "decode"
    if any(mode.keys() != rows.keys() for mode, rows in zip(modes, calendar, strict=True)):
        raise ValueError("missing indexed plans")
    return modes, dict(groups=groups, ranks=local, total=sum(local, collections.Counter()))
