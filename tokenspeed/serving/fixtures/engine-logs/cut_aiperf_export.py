#!/usr/bin/env python3
"""The AIPerf server_metrics_export.json fixtures of test_engine_logs.py (README.md here).

cut_aiperf_export.py SOURCE ENGINE OUT          write OUT: of SOURCE, the profiling phase's range, the target URL
                                                and the KEEP metrics with the statistics engine_logs.metric_parts
                                                reads (STATS; buckets only of BUCKETS); ENGINE sglang, vllm or
                                                vllm-steps (engines 0 and 1 of the metrics engine_logs.vllm_step_makeup
                                                reads; --check compares those engines' rows) or vllm-prefix (every
                                                engine's counters batch_log.py prefix-share --engine vllm reads)
cut_aiperf_export.py --check CUT FULL ENGINE    engine_logs.read_aiperf_server_metrics + metric_parts on CUT and
                                                on FULL: every field the cut gives against the full's, the chosen
                                                endpoint and (vLLM) the endpoint matching "32300"; exit 1 on a
                                                difference
cut_aiperf_export.py --records SOURCE OUT N     write OUT: of an AIPerf profile_export.jsonl SOURCE, every Nth line
                                                (0, N, 2N, ...) and every record with an error or without an
                                                input_sequence_length, each with only RECORD_METADATA, the error and
                                                the RECORD_METRICS InferenceX's request metrics read (the fixtures of
                                                serving/test_agentx_probe.py)
cut_aiperf_export.py --sessions SOURCE OUT ID[,ID...]
                                                write OUT: of an AIPerf profile_export.jsonl SOURCE, every record of
                                                the sessions (x_correlation_id) listed, every phase, each with
                                                RECORD_METADATA, x_correlation_id and RECORD_METRICS (the fixture of
                                                serving/test_request_times.py)
"""
import json, os, sys

KEEP = {  # metric: label filter (None: every series)
    "sglang": {"sglang:cuda_graph_passes": None, "sglang:queue_time_seconds": None, "sglang:num_running_reqs": None,
               "sglang:inter_token_latency_seconds": None, "sglang:spec_verify_calls": None,
               "sglang:scheduler_stage_seconds": ("category", {"run_batch", "process_batch_result"})},
    "vllm": {"vllm:prompt_tokens_by_source": None, "vllm:spec_decode_num_drafts": None,
             "vllm:spec_decode_num_accepted_tokens": None, "vllm:iteration_tokens_total": None,
             "vllm:num_requests_running": None},
    # batch_log.py step-makeup --engine vllm (engine_logs.vllm_step_makeup): two engines of a DEP8 hour
    "vllm-steps": {name: ("engine", {"0", "1"}) for name in (
        "vllm:iteration_tokens_total", "vllm:prompt_tokens_by_source", "vllm:generation_tokens",
        "vllm:request_prefill_kv_computed_tokens", "vllm:request_queue_time_seconds",
        "vllm:time_to_first_token_seconds")},
    # batch_log.py prefix-share --engine vllm: every engine's prompt tokens by source and vLLM's own hit counters
    "vllm-prefix": {"vllm:prompt_tokens_by_source": None, "vllm:prefix_cache_hits": None,
                    "vllm:prefix_cache_queries": None},
}
STATS = {"counter": ("total",), "histogram": ("count", "sum"), "gauge": ("avg", "p50", "p90", "max")}
BUCKETS = {"vllm:iteration_tokens_total", "vllm:request_prefill_kv_computed_tokens", "vllm:request_queue_time_seconds",
           "vllm:time_to_first_token_seconds"}
DROP_LABELS = {"model_name", "engine_type", "moe_ep_rank", "pp_rank"}


def cut(src, engine, out):
    d = json.load(open(src))
    res = {"schema_version": d["schema_version"], "aiperf_version": d["aiperf_version"],
           "metrics_phase": d["metrics_phase"], "input_config": {"endpoint": {"urls": d["input_config"]["endpoint"]["urls"]}},
           "summary": {"phase_time_ranges": {d["metrics_phase"]: d["summary"]["phase_time_ranges"][d["metrics_phase"]]}},
           "metrics": {}}
    for name, flt in KEEP[engine].items():
        m = d["metrics"][name]
        ser = []
        for s in m["series"]:
            if flt and s["labels"].get(flt[0]) not in flt[1]:
                continue
            c = {"endpoint_url": s["endpoint_url"],
                 "labels": {k: v for k, v in s["labels"].items() if k not in DROP_LABELS},
                 "stats": {k: s["stats"][k] for k in STATS[m["type"]] if k in s["stats"]}}
            if name in BUCKETS:
                c["buckets"] = s["buckets"]
            ser.append(c)
        res["metrics"][name] = {"type": m["type"], "series": ser}
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1, sort_keys=True)
        fh.write("\n")


RECORD_METADATA = ("benchmark_phase", "credit_issued_ns", "request_start_ns", "request_end_ns", "conversation_id",
                   "turn_index", "was_cancelled")
RECORD_METRICS = ("input_sequence_length", "output_sequence_length", "time_to_first_token", "request_latency",
                  "inter_token_latency", "full_response_inter_token_latency")


def cut_records(src, out, every):
    """--records: every ``every``th line of SOURCE and the records with an error or no input_sequence_length."""
    kept = []
    with open(src) as fh:
        for index, line in enumerate(fh):
            if not line.strip():
                continue
            rec = json.loads(line)
            metrics = rec.get("metrics") or {}
            if index % every and not rec.get("error") and "input_sequence_length" in metrics:
                continue
            row = {"metadata": {k: rec["metadata"][k] for k in RECORD_METADATA if k in (rec.get("metadata") or {})},
                   "metrics": {k: metrics[k] for k in RECORD_METRICS if k in metrics}}
            if rec.get("error"):
                row["error"] = rec["error"]
            kept.append(json.dumps(row, sort_keys=True))
    with open(out, "w") as fh:
        fh.write("\n".join(kept) + "\n")


def cut_sessions(src, out, ids):
    """--sessions: every record of the sessions (x_correlation_id) in ids, with RECORD_METADATA, x_correlation_id
    and RECORD_METRICS."""
    keep, kept = set(ids), []
    with open(src) as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            meta, metrics = rec.get("metadata") or {}, rec.get("metrics") or {}
            if meta.get("x_correlation_id") not in keep:
                continue
            row = {"metadata": {k: meta[k] for k in RECORD_METADATA + ("x_correlation_id",) if k in meta},
                   "metrics": {k: metrics[k] for k in RECORD_METRICS if k in metrics}}
            if rec.get("error"):
                row["error"] = rec["error"]
            kept.append(json.dumps(row, sort_keys=True))
    with open(out, "w") as fh:
        fh.write("\n".join(kept) + "\n")


def flat(x, p=""):
    if isinstance(x, dict):
        out = {}
        for k, v in x.items():
            out.update(flat(v, f"{p}/{k}"))
        return out
    return {p: x}


def check(cut_path, full_path, engine):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    import engine_logs as EL

    def fields(path):
        n = EL.read_aiperf_server_metrics(path)
        if engine == "vllm-steps":  # the kept engines' rows of vllm_step_makeup (the cut has two engines, so no "all")
            res = EL.vllm_step_makeup(n, threshold=8192, min_tokens=1024.0)
            out = flat({r: res["ranks"][r] for r in ("0", "1")})
            out["/endpoint"] = n["endpoint"]
            return out
        parts = EL.metric_parts(n, "vllm" if engine == "vllm-prefix" else engine)
        parts.pop("source")
        out = flat(parts)
        out["/endpoint"] = n["endpoint"]
        if engine == "vllm":
            out["/endpoint 32300"] = EL.read_aiperf_server_metrics(path, "32300")["endpoint"]
        return out

    c, f = fields(cut_path), fields(full_path)
    diff = sorted(k for k in c if c[k] != f.get(k, "<absent>"))
    for k in sorted(c):
        print(f"{'DIFF' if k in diff else 'same'} {k}: cut {c[k]!r} full {f.get(k, '<absent>')!r}")
    print(f"{engine}: {len(c)} fields of the cut, {len(c) - len(diff)} equal to the full export's, {len(diff)} differ; "
          f"{len(set(f) - set(c))} fields only in the full export's")
    return 1 if diff else 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["--sessions"] and len(sys.argv) == 5:
        sys.exit(cut_sessions(sys.argv[2], sys.argv[3], sys.argv[4].split(",")))
    if sys.argv[1:2] == ["--records"] and len(sys.argv) == 5:
        sys.exit(cut_records(sys.argv[2], sys.argv[3], int(sys.argv[4])))
    if sys.argv[1:2] == ["--check"] and len(sys.argv) == 5:
        sys.exit(check(*sys.argv[2:5]))
    if len(sys.argv) != 4 or sys.argv[2] not in KEEP:
        sys.exit(__doc__)
    cut(*sys.argv[1:4])
