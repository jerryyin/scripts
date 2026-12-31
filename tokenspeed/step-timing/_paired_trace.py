"""Work-selected RocPD analysis for kernel_components. All intervals are integer, half-open nanoseconds."""

import bisect
import gzip
import json
import re
import sqlite3
import tempfile
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path


class Rejected(ValueError):
    pass


def check(ok, reason):
    if not ok:
        raise Rejected(reason)


def span(rows, union, *bounds):
    kernels = [r for r in rows if r["kind"] == "kernel"]
    copies = [r for r in rows if r["kind"] == "copy"]
    k, c, both = union(kernels, *bounds), union(copies, *bounds), union(kernels + copies, *bounds)
    return dict(kernel=k, copy=c, overlap=k + c - both, activity=both)


def markers(ranges, calls, lo, hi):
    """Identify stream boundaries by two unique HIP calls and their recorded GPU barriers."""
    records = [a for a in calls if a["fn"].startswith("hipEventRecord")]
    starts = [a["start"] for a in records]
    used, handles = set(), set()

    def edge(bracket):
        left, right = bracket
        subset = records[bisect.bisect_left(starts, left + lo):bisect.bisect_right(starts, right + hi)]
        check(len(subset) == 1, "marker_count")
        a = subset[0]
        check(a["start"] >= left + hi and a["end"] <= right + lo, "marker_clock")
        check(a["id"] not in used, "marker_reused")
        used.add(a["id"])
        events = [r for r in a["children"] if r["kind"] == "event"]
        check(len(events) == 1 and events[0].get("queue") is not None and events[0].get("handle"), "marker_event")
        event = events[0]
        check("RECORD" in event.get("name", "").upper() and event.get("source_queue") == event["queue"],
              "marker_operation")
        check(event["handle"] not in handles, "marker_reused")
        handles.add(event["handle"])
        return event

    mapping = {}
    for m in ranges:
        first, last = edge(m["record_start_ns"]), edge(m["record_end_ns"])
        check(first["handle"] != last["handle"] and first["end"] <= last["start"], "marker_order")
        check(first["queue"] == last["queue"] and first.get("agent") == last.get("agent"), "marker_queue")
        streams = {x["stream"] for x in (first, last) if "stream" in x}
        check(len(streams) <= 1, "marker_stream")
        m.update(edges=[first["corr"], last["corr"]], queue=first["queue"], trace_stream=next(iter(streams), None),
                 device_ns=[first["end"], last["start"]])
        identity = (m["queue"], m["trace_stream"], m.get("handle"))
        check(mapping.setdefault(m["stream"], identity) == identity, "stream_changed")


def correlate(owner, trace, launch, spec, rules, clock, sending, offsets):
    samples, lo, hi = clock
    host, tid, ranges = launch["host"], launch["tid"], launch["ranges"]
    left, right = host["before"][3], host["after"][0]
    check(samples[0][3] < left <= right < launch["hi_ns"] < samples[1][0], "clock_coverage")
    check(left + offsets[0] >= sending[0] and launch["hi_ns"] + offsets[1] < sending[1], "phase_crossing")
    check(left <= host["after"][3] and host["before"][2] <= host["after"][2], "clock_order")
    calls = owner.ANALYZE_TRACE.rocpd_calls(trace, left + lo, right + hi)
    other = sum(len(a["children"]) for a in calls if a["tid"] != tid)
    calls = [a for a in calls if a["tid"] == tid]
    check(calls, "unmatched_launch")
    for a in calls:
        check(left + hi <= a["start"] <= a["end"] <= right + lo, "api_clock")
        if a["children"] or re.search("Launch|^hipMemcpy|^hipEventRecord", a["fn"]):
            check(a["corr"] and a["corr"] > 0 and not a["duplicate"], "ambiguous_api")
        for r in a["children"]:
            check(r.get("tid") == tid, "activity_thread")
            check(a["start"] <= r["start"] <= r["end"] <= launch["hi_ns"] + lo, "activity_clock")
            check(not r["duplicate_dispatch"], "duplicate_dispatch")
    markers(ranges, calls, lo, hi)
    activities, by_lane, by_range, replayed = [], defaultdict(list), defaultdict(list), set()
    agents = {r.get("agent") for a in calls for r in a["children"] if r["kind"] in ("kernel", "event")}
    check(len(agents) == 1 and None not in agents, "agent")
    agent = agents.pop()
    check(trace.execute("select 1 from p_info_agent where id=? and type='GPU'", (agent,)).fetchone(), "agent")
    for a in calls:
        children = a["children"]
        work = [r for r in children if r["kind"] in ("kernel", "copy")]
        graphs = [r for r in children if r["kind"] == "graph"]
        graph = a["fn"].startswith("hipGraphLaunch")
        if graph:
            check(len(graphs) == 1 and graphs[0].get("exec_id") and graphs[0].get("agent") == agent
                  and graphs[0]["kernels"] == sum(r["kind"] == "kernel" for r in work), "graph_count")
        else:
            check(not graphs, "unexpected_graph")
        if not work and not graph:
            check(not re.search("LaunchKernel|ModuleLaunch|LaunchCooperative", a["fn"]), "unmatched_launch_api")
            continue
        enclosing = [j for j, m in enumerate(ranges)
                     if m["begin_ns"] + hi <= a["start"] and a["end"] <= m["return_ns"] + lo]
        replay = [j for j in enclosing if "graph" in ranges[j]]
        if graph:
            # TokenSpeed can nest round_graph on the draft stream inside decode for the same generation.
            check(len(replay) == 1 or (len(replay) == 2 and [ranges[j]["name"] for j in replay] ==
                  ["decode", "round_graph"] and ranges[replay[0]]["graph"] == ranges[replay[1]]["graph"]),
                  "ambiguous_replay")
            j = replay[-1]
            replayed.update(replay)
            a.update(generation=ranges[j]["graph"], replay_range=j)
            check(graphs[0].get("queue") == ranges[j]["queue"], "graph_queue")
        for r in work:
            check(r.get("name") and r.get("stream") is not None, "missing_stream_or_name")
            if graph:
                check(r.get("exec_id") == graphs[0]["exec_id"] and r.get("node"), "graph_identity")
            else:
                check(not r.get("exec_id") and not r.get("node"), "unlinked_graph")
            if r["kind"] == "copy":
                check(agent in (r.get("src"), r.get("dst")), "copy_agent")
            else:
                check("queue" in r and "dispatch" in r, "kernel_identity")
                r["kernel"] = r["name"]
            matches = []
            for j in ([a["replay_range"]] if graph else enclosing):
                m = ranges[j]
                if m["trace_stream"] is not None and m["trace_stream"] != r["stream"]:
                    continue
                if not graph and r.get("queue") != m["queue"] and m["trace_stream"] is None:
                    continue
                x, y = m["device_ns"]
                if x <= r["start"] <= r["end"] <= y:
                    matches.append(j)
            check(matches and len({ranges[j]["stream"] for j in matches}) == 1, "stream_or_interval")
            check(all(ranges[j]["begin_ns"] <= ranges[k]["begin_ns"] and ranges[k]["return_ns"] <= ranges[j]["return_ns"]
                      for j, k in zip(matches, matches[1:])), "ambiguous_range")
            r["range_ids"] = matches
            for j in matches:
                by_range[j].append(r)
            by_lane[r["stream"], r.get("queue")].append(r)
            activities.append(r)
    check(replayed == {j for j, m in enumerate(ranges) if "graph" in m}, "missing_replay")
    check(not launch["live"] or any(r["kind"] == "kernel" for r in activities), "unmatched_launch")
    streams, reverse = {}, {}
    for r in activities:
        local = ranges[r["range_ids"][-1]]["stream"]
        check(streams.setdefault(local, r["stream"]) == r["stream"]
              and reverse.setdefault(r["stream"], local) == local, "ambiguous_stream")
    union = owner.busy_union_ns
    kernels = sorted((r for r in activities if r["kind"] == "kernel"), key=lambda r: (r["start"], r["dispatch"]))
    owner.assign_parts(owner.classify_by_parts(kernels, spec), *rules[:2])
    parts = defaultdict(list)
    for r in kernels:
        parts[r["part"]].append(r)
    first, last = min(m["device_ns"][0] for m in ranges), max(m["device_ns"][1] for m in ranges)
    check(not trace.execute("""select 1 from orphan where kind in ('kernel','copy','graph') and start>=?
        and start<? and end>? and (tid=? or tid is null) limit 1""", (left + lo, last, first, tid)).fetchone(),
          "orphan_activity")
    observed = owner.ANALYZE_TRACE.rocpd_overlap(trace, agent, first, last)
    lanes = owner._other_stream_index(observed)
    for j, m in enumerate(ranges):
        m["attributed_ns"] = span(by_range[j], union)
        stream = m["trace_stream"] if m["trace_stream"] is not None else streams.get(m["stream"])
        if stream is not None:
            x, y = m["device_ns"]
            inside = []
            for (s, _), (rows, starts, longest) in lanes.items():
                if s == stream:
                    inside.extend(rows[bisect.bisect_left(starts, x-longest):bisect.bisect_left(starts, y)])
            m["stream_ns"] = span(inside, union, x, y)
            m["stream_ns"]["uncovered"] = y - x - m["stream_ns"]["activity"]
    totals = span(activities, union)
    totals["uncovered"] = last - first - totals["activity"]
    launch.update(calls=calls, other_thread_children=other, device_ns=[first, last], union_ns=totals,
                  observed_ns=span(observed, union, first, last),
                  parts_ns={part: union(iv) for part, iv in parts.items()},
                  lanes=[[s, q, span(rows, union)] for (s, q), rows in by_lane.items()])
    return launch


def readonly(path):
    for suffix in ("-wal", "-journal"):
        if Path(str(path) + suffix).exists():
            raise ValueError(f"unfinalized SQLite input: {path.name}")
    return closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True))


def reduce_pair(owner, db, events, capture, spool):
    device = owner._load_owner("tokenspeed/serving", "_request_device")
    analyze = owner.ANALYZE_TRACE
    db.row_factory = sqlite3.Row
    summary = json.loads(db.execute("select value from meta where name='summary'").fetchone()[0])
    role, parts = {"tokenspeed": ("device", "parts-ts-dp8ep8.json"),
                   "vllm": ("worker", "parts-vllm-dep8-ee51a202.json")}[summary["engine"]]
    spec = owner.read_parts(Path(__file__).with_name(parts))
    rules = owner.load_parts(spec)
    [sending] = [w[1:] for w in summary["windows_ns"] if w[0] == "sending"]
    clock = analyze.trace_clock(capture)
    offsets = summary["offset_bounds_ns"]
    offsets = [max(offsets[0], *(w-z for a, b, w, z in clock[0])),
               min(offsets[1], *(w-a for a, b, w, z in clock[0]))]
    if offsets[0] > offsets[1]:
        raise ValueError("incompatible Unix/monotonic brackets")
    candidates = {i: (shape, reasons) for i, shape, reasons in device.trace_candidates(db)}
    wanted = sorted({j for i, (_, reasons) in candidates.items() if not reasons for j in (i-1, i, i+1)})
    pids = [summary["streams"][f"{dp}/{role}"]["pid"] for dp in range(8)]
    if len(set(pids)) != 8:
        raise ValueError("reused worker PID")
    paths = {}
    for path in sorted(capture.rglob("*.db")):
        with readonly(path) as trace:
            _, pid = analyze.rocpd_tables(trace)
            if pid in paths:
                raise ValueError("duplicate profiler PID")
            paths[pid] = path
    failures, positions, traces = {}, {}, {}
    bounds = {r[0]: (r[1], r[2]) for r in db.execute("select i,first_ns,last_ns from groups")}
    overlaps = db.execute("""with windows as (
        select dp,i,json_extract(host,'$.before[3]') a,json_extract(host,'$.after[0]') b from launch
    ), adjacent as (
        select dp,i,a,b,max(b) over (partition by dp order by a rows between unbounded preceding and 1 preceding) prev,
               lead(a) over (partition by dp order by a) nxt from windows
    ) select i,dp from adjacent where a<prev or b>nxt""")
    overlaps = {tuple(row) for row in overlaps}
    for dp, pid in enumerate(pids):
        if pid not in paths:
            failures.update({(i, dp): "missing_trace_peer" for i in wanted})
            continue
        with readonly(paths[pid]) as trace, (events / "device" / f"{role}-{dp}-{pid}.jsonl").open("rb") as side:
            key, actual = analyze.rocpd_tables(trace)
            if actual != pid:
                raise ValueError("changed profiler PID")
            stats = traces[dp] = analyze.rocpd_index(trace, key)
            start, stop = trace.execute("select min(start),max(end) from api").fetchone()
            stats.update(pid=pid, api_bounds_ns=[start, stop])
            for i in wanted:
                if (i, dp) in overlaps:
                    failures[i, dp] = "overlapping_submissions"
                    continue
                if start is None or bounds[i][1] + clock[2] < start or bounds[i][0] + clock[1] > stop:
                    failures[i, dp] = "unmatched_launch"
                    continue
                launch = device.trace_launch(db, side, role, pid, dp, i)
                try:
                    record = correlate(owner, trace, launch, spec, rules, clock, sending, offsets)
                except Rejected as e:
                    failures[i, dp] = str(e)
                    continue
                pos = spool.tell()
                spool.write(gzip.compress((device.packed(record) + "\n").encode(), compresslevel=1, mtime=0))
                positions[i, dp] = pos, spool.tell()
    retained, rejected, totals, hits = set(), Counter(), Counter(), Counter()
    centers = []
    for i, (shape, reasons) in candidates.items():
        totals[shape] += 1
        if not reasons:
            reasons.update(failures[j, dp] for j in (i-1, i, i+1) for dp in range(8) if (j, dp) in failures)
        if reasons:
            rejected.update(reasons)
        else:
            retained.update((i-1, i, i+1))
            hits[shape] += 1
        centers.append([i, shape, sorted(reasons)])
    return dict(device=summary, parts=parts, clock=clock, unix_offset_ns=offsets, trace=traces, candidates=totals, kept=hits,
                rejected_centers=rejected, rejected_launches=Counter(failures.values()),
                failures=[[i, dp, reason] for (i, dp), reason in sorted(failures.items())],
                centers=centers, groups=sorted(retained)), positions


def run(owner, args):
    """Write one gzip member per unique rank and group, then publish the coverage manifest last."""
    database, events, capture, out = map(Path, args)
    out.mkdir()
    with readonly(database) as db, tempfile.TemporaryFile() as spool:
        manifest, positions = reduce_pair(owner, db, events, capture, spool)
        with (out / "launches.jsonl.gz").open("xb") as f:
            for i in manifest["groups"]:
                for dp in range(8):
                    start, end = positions[i, dp]
                    spool.seek(start)
                    f.write(spool.read(end - start))
        (out / "coverage.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: manifest[k] for k in ("candidates", "kept", "rejected_centers", "rejected_launches")}))
