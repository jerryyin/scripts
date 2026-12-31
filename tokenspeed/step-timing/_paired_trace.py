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


def marker_reader(calls, lo, hi):
    """Match event records by bracket and correlation. Handles alone can be recycled."""
    records = [a for a in calls if a["fn"].startswith("hipEventRecord")]
    starts = [a["start"] for a in records]
    used = set()

    def edge(bracket):
        left, right = bracket
        subset = records[bisect.bisect_left(starts, left + lo):bisect.bisect_right(starts, right + hi)]
        check(len(subset) == 1, "marker_count")
        a = subset[0]
        check(a["start"] >= left + hi and a["end"] <= right + lo, "marker_clock")
        check(a["corr"] and a["corr"] > 0 and not a["duplicate"], "ambiguous_api")
        check(a["id"] not in used, "marker_reused")
        used.add(a["id"])
        events = [r for r in a["children"] if r["kind"] == "event"]
        check(len(events) == 1 and events[0].get("queue") is not None and events[0].get("handle"), "marker_event")
        event = events[0]
        check(event.get("tid") == a["tid"], "activity_thread")
        check("RECORD" in event.get("name", "").upper() and event.get("source_queue") == event["queue"],
              "marker_operation")
        return a, event

    return edge


def markers(ranges, calls, lo, hi):
    edge = marker_reader(calls, lo, hi)
    mapping, handles = {}, set()
    enqueue = False
    for m in ranges:
        a, first = edge(m["record_start_ns"])
        b, last = edge(m["record_end_ns"])
        for r in (first, last):
            check(r["handle"] not in handles, "marker_reused")
            handles.add(r["handle"])
        check(first["end"] <= last["start"], "marker_order")
        enqueue |= first["start"] < a["end"] or last["start"] < b["end"]
        check(first["queue"] == last["queue"] and first.get("agent") == last.get("agent"), "marker_queue")
        streams = {x["stream"] for x in (first, last) if "stream" in x}
        check(len(streams) <= 1, "marker_stream")
        m.update(edges=[first["corr"], last["corr"]], queue=first["queue"], trace_stream=next(iter(streams), None),
                 device_ns=[first["end"], last["start"]])
        identity = (m["queue"], m["trace_stream"], m.get("handle"))
        check(mapping.setdefault(m["stream"], identity) == identity, "stream_changed")
    # Keep prior order failures visible even if an earlier pair superficially passed.
    check(not enqueue, "marker_enqueue")


def host_ranges(ranges, a, lo, hi):
    return [j for j, m in enumerate(ranges)
            if m["begin_ns"] + hi <= a["start"] and a["end"] <= m["return_ns"] + lo]


def replay_ranges(ranges, enclosing):
    replay = [j for j in enclosing if "graph" in ranges[j]]
    # TokenSpeed can nest round_graph on the draft stream inside decode for the same generation.
    check(len(replay) == 1 or (len(replay) == 2 and [ranges[j]["name"] for j in replay] ==
          ["decode", "round_graph"] and ranges[replay[0]]["graph"] == ranges[replay[1]]["graph"]),
          "ambiguous_replay")
    return replay


def submission(owner, trace, launch, clock, sending, offsets):
    samples, lo, hi = clock
    host = launch["host"]
    left, right = host["before"][3], host["after"][0]
    check(samples[0][3] < left <= right < launch["hi_ns"] < samples[1][0], "clock_coverage")
    check(left + offsets[0] >= sending[0] and launch["hi_ns"] + offsets[1] < sending[1], "phase_crossing")
    check(left <= host["after"][3] and host["before"][2] <= host["after"][2], "clock_order")
    return owner.ANALYZE_TRACE.rocpd_calls(trace, left + lo, right + hi)


def correlate(owner, trace, launch, spec, rules, clock, calls):
    _, lo, hi = clock
    host, tid, ranges = launch["host"], launch["tid"], launch["ranges"]
    left, right = host["before"][3], host["after"][0]
    other = sum(len(a["children"]) for a in calls if a["tid"] != tid)
    calls = [a for a in calls if a["tid"] == tid]
    check(calls, "unmatched_launch")
    for a in calls:
        check(left + hi <= a["start"] <= a["end"] <= right + lo, "api_clock")
        if a["children"] or re.search("Launch|^hipMemcpy|^hipEventRecord", a["fn"]):
            reason = owner.ANALYZE_TRACE.rocpd_link_error(a)
            check(not reason, reason)
        for r in a["children"]:
            check(a["start"] <= r["start"] <= r["end"] <= launch["hi_ns"] + lo, "activity_clock")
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
            check(graphs[0].get("agent") == agent, "graph_agent")
        if not work:
            continue
        enclosing = host_ranges(ranges, a, lo, hi)
        if graph:
            replay = replay_ranges(ranges, enclosing)
            j = replay[-1]
            check(replayed.isdisjoint(replay), "repeated_replay")
            replayed.update(replay)
            a.update(generation=ranges[j]["graph"], replay_range=j)
            check(graphs[0].get("queue") and graphs[0]["queue"] == ranges[j]["queue"], "graph_queue")
        for r in work:
            if r["kind"] == "copy":
                check(agent in (r.get("src"), r.get("dst")), "copy_agent")
            else:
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


def marker_witnesses(ranges, calls, lo, hi, counts, offsets):
    """Keep clock and stream witnesses even when the event intervals contradict device order."""
    edge = marker_reader(calls, lo, hi)
    witnesses, streams = {}, defaultdict(set)
    for j, m in enumerate(ranges):
        try:
            a, first = edge(m["record_start_ns"])
            b, last = edge(m["record_end_ns"])
            check(first.get("agent") == last.get("agent") and first["queue"] == last["queue"], "marker_queue")
            check("stream" in first and first["stream"] == last.get("stream"), "marker_stream")
        except Rejected as e:
            counts[str(e)] += 1
            continue
        counts["marker_pairs"] += 1
        for api, event, (left, right) in ((a, first, m["record_start_ns"]), (b, last, m["record_end_ns"])):
            offsets.append((api["end"] - right, api["start"] - left))
            counts["start_in_api"] += int(api["start"] <= event["start"] <= api["end"])
            counts["end_after_api"] += int(event["end"] > api["end"])
        counts["inverted_pairs"] += int(first["end"] > last["start"])
        streams[m["stream"]].add((first["stream"], first["queue"], m.get("handle")))
        witnesses[j] = first, last
    for j in list(witnesses):
        if len(streams[ranges[j]["stream"]]) != 1:
            counts["stream_changed"] += 1
            del witnesses[j]
    return witnesses


def breakable_segments(db, side, launch):
    """Read vLLM's captured segment counts for the replay ranges of one worker submission."""
    counts = {}
    for j, m in enumerate(launch["ranges"]):
        if m["name"] != "replay" or "graph" not in m:
            continue
        row = db.execute("""select seq,byte,mono,wall from graph join source using(dp,seq)
            where dp=? and g=? and kind='breakable' and role='worker' and event='capture'""",
                         (launch["dp"], m["graph"])).fetchone()
        if not row or row["seq"] >= launch["submit"]:
            raise ValueError("missing breakable capture")
        side.seek(row["byte"])
        e = json.loads(side.readline())
        n, breaks = e["segments"], e["breaks"]
        if ((e["event"], e["role"], e["kind"], e["rank"], e["pid"], e["seq"], e["graph"])
                != ("capture", "worker", "breakable", launch["dp"], launch["pid"], row["seq"], m["graph"])
                or e["anchor"][:2] != [row["mono"], row["wall"]]
                or type(n) is not int or type(breaks) is not int or n < 1 or n != breaks + 1):
            raise ValueError("inconsistent breakable capture")
        counts[j] = n
    return counts


def linked_submission(owner, launch, calls, clock, gpus, selected, segments):
    """Associate host submissions, never using device interval proximity or marker duration."""
    _, lo, hi = clock
    host, tid, ranges = launch["host"], launch["tid"], launch["ranges"]
    left, right = host["before"][3], host["after"][0]
    counts, issues = Counter(), Counter()
    local = []
    for a in calls:
        if a["tid"] != tid:
            selected[a["id"]] = "other_thread"
        elif not left + hi <= a["start"] <= a["end"] <= right + lo:
            selected[a["id"]] = "api_clock"
            issues["api_clock"] += 1
        elif a["children"] or re.search("Launch|^hipMemcpy|^hipEventRecord", a["fn"]):
            local.append(dict(a, children=[r.copy() for r in a["children"]]))
    offsets = []
    witnesses = marker_witnesses(ranges, local, lo, hi, counts, offsets)
    agents = {first.get("agent") for first, last in witnesses.values()}
    agent = next(iter(agents)) if len(agents) == 1 else None
    if len(witnesses) != len(ranges):
        issues["incomplete_markers"] += len(ranges) - len(witnesses)
    if agent not in gpus:
        issues["no_marker_agent"] += 1
    intervals, replays = [], defaultdict(list)
    for a in local:
        children = a["children"]
        rows = [r for r in children if r["kind"] in ("kernel", "copy")]
        graph = a["fn"].startswith("hipGraphLaunch")
        reason = owner.ANALYZE_TRACE.rocpd_link_error(a)
        if not reason and not rows:
            if a["fn"].startswith("hipMemcpy"):
                reason = "memcpy_without_activity"
            else:
                continue
        if not reason and agent not in gpus:
            reason = "no_marker_agent"
        if not reason and any(r.get("agent") != agent for r in children if r["kind"] in ("graph", "kernel")):
            reason = "agent"
        if not reason and any(agent not in (r["src"], r["dst"]) for r in rows if r["kind"] == "copy"):
            reason = "copy_agent"
        selected[a["id"]] = reason
        if reason:
            issues[reason] += 1
            a["excluded"] = reason
            continue
        counts["work_apis"] += 1
        enclosing = host_ranges(ranges, a, lo, hi)
        if graph:
            summary = next(r for r in children if r["kind"] == "graph")
            counts["graphs"] += 1
            counts["graph_nodes_zero"] += sum(r["node"] == 0 for r in rows)
            counts["summary_in_api"] += int(a["start"] <= summary["start"] <= summary["end"] <= a["end"])
            counts["zero_summary_queue"] += int(summary.get("queue") == 0)
            try:
                replay = replay_ranges(ranges, enclosing)
                j = replay[-1]
                check(j in witnesses and all(r["stream"] == witnesses[j][0]["stream"] for r in rows),
                      "replay_stream")
                a.update(host_generation=ranges[j]["graph"], host_replay=j)
                for index in replay:
                    replays[index].append(summary["exec_id"])
                enclosing = [j]
            except Rejected as e:
                issues[str(e)] += 1
                enclosing = []
        for r in rows:
            counts[r["kind"]] += 1
            counts["start_after_return"] += int(r["start"] > a["end"])
            if r["kind"] == "copy":
                counts["copy_bytes"] += r["bytes"]
                counts["copy_without_queue"] += int("queue" not in r)
            else:
                counts["graph_kernels"] += int(graph)
                counts["memcpy_kernels"] += int(a["fn"].startswith("hipMemcpy"))
            matches = [j for j in enclosing if j in witnesses and witnesses[j][0]["stream"] == r["stream"]]
            r["host_ranges"] = matches
            if not matches:
                counts["unmarked" if not enclosing else "no_stream_match"] += 1
            else:
                first, last = witnesses[matches[-1]]
                counts["before_open_completion"] += int(r["start"] < first["end"])
                counts["after_close_completion"] += int(r["end"] > last["end"])
            if not a["start"] <= r["start"] < r["end"] <= launch["hi_ns"] + lo:
                r["interval_error"] = "activity_clock"
                counts["activity_clock"] += 1
            else:
                intervals.append(r)
    for j, m in enumerate(ranges):
        if "graph" not in m:
            continue
        expected, actual = segments.get(j, 1), replays[j]
        if len(actual) > expected or len(set(actual)) != len(actual):
            issues["repeated_replay"] += 1
        elif len(actual) < expected:
            issues["missing_replay"] += 1
        if j in segments:
            counts["breakable_segments"] += expected
    if launch["live"] and not counts["kernel"]:
        issues["unmatched_launch"] += 1
    doc = dict(launch, calls=local, counts=counts, issues=issues, agent=agent,
               marker_offset_ns=intersect(offsets),
               marker_stacks={j: [a["corr"], b["corr"]] for j, (a, b) in witnesses.items()},
               raw_union_ns=span(intervals, owner.busy_union_ns))
    return doc, intervals


def intersect(offsets):
    """Intersect admissible constant API minus observer offsets from matched host brackets."""
    if offsets:
        return [max(lo for lo, hi in offsets), min(hi for lo, hi in offsets)]


def write_row(file, row):
    file.write((json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n").encode())


def finish_links(owner, trace, dp, stats, selected, intervals, unlinked):
    residual, extra = Counter(), []
    for row in owner.ANALYZE_TRACE.rocpd_residual(trace, selected):
        residual[row["kind"] + "/" + row["reason"]] += 1
        write_row(unlinked, dict(dp=dp, pid=stats["pid"], **row))
        if row["start"] < row["end"]:
            extra.append(row)
    for kind in ("kernel", "copy"):
        excluded = sum(n for k, n in residual.items() if k.startswith(kind + "/"))
        check(stats["links"][kind] + excluded == stats.get(kind, 0), "unbalanced_activity")
    union = owner.busy_union_ns
    raw = span(intervals, union)
    raw["unlinked"] = union(extra)
    raw["combined"] = union(intervals + extra)
    raw["intersection_unlinked"] = raw["activity"] + raw["unlinked"] - raw["combined"]
    stats.update(unlinked=residual, raw_union_ns=raw)


def readonly(path):
    for suffix in ("-wal", "-journal"):
        if Path(str(path) + suffix).exists():
            raise ValueError(f"unfinalized SQLite input: {path.name}")
    return closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True))


def reduce_pair(owner, db, events, capture, spool, links, unlinked):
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
    failures, positions, traces, diagnostics = {}, {}, {}, {}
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
            stats.update(pid=pid, api_bounds_ns=[start, stop], links=Counter(), link_issues=Counter())
            gpus = {r[0] for r in trace.execute("select id from p_info_agent where type='GPU'")}
            selected, intervals, bracket_offsets = {}, [], []
            for i in wanted:
                if (i, dp) in overlaps:
                    failures[i, dp] = "overlapping_submissions"
                    continue
                if start is None or bounds[i][1] + clock[2] < start or bounds[i][0] + clock[1] > stop:
                    failures[i, dp] = "unmatched_launch"
                    continue
                launch = device.trace_launch(db, side, role, pid, dp, i)
                try:
                    calls = submission(owner, trace, launch, clock, sending, offsets)
                except Rejected as e:
                    failures[i, dp] = str(e)
                    continue
                segments = breakable_segments(db, side, launch) if role == "worker" else {}
                doc, activity = linked_submission(owner, launch, calls, clock, gpus, selected, segments)
                if doc["marker_offset_ns"]:
                    bracket_offsets.append(doc["marker_offset_ns"])
                stats["links"].update(doc["counts"])
                stats["link_issues"].update(doc["issues"])
                diagnostics[i, dp] = sorted(doc["issues"])
                write_row(links, doc)
                intervals.extend(dict(kind=r["kind"], start=r["start"], end=r["end"]) for r in activity)
                try:
                    record = correlate(owner, trace, launch, spec, rules, clock, calls)
                except Rejected as e:
                    failures[i, dp] = str(e)
                    continue
                pos = spool.tell()
                spool.write(gzip.compress((device.packed(record) + "\n").encode(), compresslevel=1, mtime=0))
                positions[i, dp] = pos, spool.tell()
            stats["marker_offset_ns"] = intersect(bracket_offsets)
            finish_links(owner, trace, dp, stats, selected, intervals, unlinked)
    retained, rejected, totals, hits = set(), Counter(), Counter(), Counter()
    linked_centers = []
    centers = []
    for i, (shape, reasons) in candidates.items():
        totals[shape] += 1
        if not reasons:
            if all(diagnostics.get((j, dp)) == [] for j in (i-1, i, i+1) for dp in range(8)):
                linked_centers.append([i, shape])
            reasons.update(failures[j, dp] for j in (i-1, i, i+1) for dp in range(8) if (j, dp) in failures)
        if reasons:
            rejected.update(reasons)
        else:
            retained.update((i-1, i, i+1))
            hits[shape] += 1
        centers.append([i, shape, sorted(reasons)])
    linked_groups = sorted({j for i, shape in linked_centers for j in (i-1, i, i+1)})
    return dict(device=summary, extra_pids=sorted(paths.keys() - set(pids)), parts=parts,
                clock=clock, unix_offset_ns=offsets, trace=traces, candidates=totals, kept=hits,
                linked_groups=linked_groups, linked_shapes=Counter(shape for i, shape in linked_centers),
                linked_counts=sum((t["links"] for t in traces.values()), Counter()),
                rejected_centers=rejected, rejected_launches=Counter(failures.values()),
                failures=[[i, dp, reason] for (i, dp), reason in sorted(failures.items())],
                centers=centers, groups=sorted(retained), linked_centers=linked_centers,
                link_issues=[[i, dp, reasons] for (i, dp), reasons in sorted(diagnostics.items()) if reasons]), positions


def run(owner, args):
    """Write one gzip member per unique rank and group, then publish the coverage manifest last."""
    database, events, capture, out = map(Path, args)
    out.mkdir()
    with readonly(database) as db, tempfile.TemporaryFile() as spool:
        with gzip.GzipFile(out / "links.jsonl.gz", "xb", compresslevel=1, mtime=0) as links, \
                gzip.GzipFile(out / "unlinked.jsonl.gz", "xb", compresslevel=1, mtime=0) as unlinked:
            manifest, positions = reduce_pair(owner, db, events, capture, spool, links, unlinked)
        with (out / "launches.jsonl.gz").open("xb") as f:
            for i in manifest["groups"]:
                for dp in range(8):
                    start, end = positions[i, dp]
                    spool.seek(start)
                    f.write(spool.read(end - start))
        (out / "coverage.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: manifest[k] for k in ("candidates", "kept", "rejected_centers", "rejected_launches")}))
