#!/usr/bin/env python3
"""The AIPerf server_metrics_export.json fixtures of test_engine_logs.py (README.md here).

cut_aiperf_export.py SOURCE ENGINE OUT          write OUT: of SOURCE, the profiling phase's range, the target URL
                                                and the KEEP metrics with the statistics engine_logs.metric_parts
                                                reads (STATS; buckets only of BUCKETS)
cut_aiperf_export.py --check CUT FULL ENGINE    engine_logs.read_aiperf_server_metrics + metric_parts on CUT and
                                                on FULL: every field the cut gives against the full's, the chosen
                                                endpoint and (vLLM) the endpoint matching "32300"; exit 1 on a
                                                difference
"""
import json, os, sys

KEEP = {  # metric: label filter (None: every series)
    "sglang": {"sglang:cuda_graph_passes": None, "sglang:queue_time_seconds": None, "sglang:num_running_reqs": None,
               "sglang:inter_token_latency_seconds": None, "sglang:spec_verify_calls": None,
               "sglang:scheduler_stage_seconds": ("category", {"run_batch", "process_batch_result"})},
    "vllm": {"vllm:prompt_tokens_by_source": None, "vllm:spec_decode_num_drafts": None,
             "vllm:spec_decode_num_accepted_tokens": None, "vllm:iteration_tokens_total": None,
             "vllm:num_requests_running": None},
}
STATS = {"counter": ("total",), "histogram": ("count", "sum"), "gauge": ("avg", "p50", "p90", "max")}
BUCKETS = {"vllm:iteration_tokens_total"}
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
        parts = EL.metric_parts(n, engine)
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
    if sys.argv[1:2] == ["--check"] and len(sys.argv) == 5:
        sys.exit(check(*sys.argv[2:5]))
    if len(sys.argv) != 4 or sys.argv[2] not in KEEP:
        sys.exit(__doc__)
    cut(*sys.argv[1:4])
