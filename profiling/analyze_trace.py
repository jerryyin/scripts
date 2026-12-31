#!/usr/bin/env python3
"""Per-decode-step GPU time breakdown from torch-profiler Chrome traces
(TokenSpeed /start_profile output, one <id>-DP<d>-TP<t>.trace.json.gz per rank)
or rocprofv3 kernel-trace CSV (--kernel-trace --output-format csv).

stdlib only. Usage:
  analyze_trace.py --categories categories.json --out OUTDIR [--step-mode launch|gap|anchor]
                   [--gap-us 300] [--skip-steps 2] TRACE [TRACE ...]
Each TRACE file is one rank (rank label = DPx-TPy tag from file name, else index).
rocprofv3 CSV: one file may hold several agents/processes; each becomes a rank. A TRACE ending in .csv or .csv.gz
(the gzipped <pid>_kernel_trace.csv.gz a campaign keeps, read in place, as kernel_components.py --trace reads it) is
a rocprofv3 CSV; any other TRACE is a Chrome trace (.json or .json.gz).

Step boundaries:
  launch: host-side hipGraphLaunch/cudaGraphLaunch (cat cuda_runtime) starts a step;
          a step = [launch_i, launch_{i+1}); kernels are assigned by GPU start ts.
          Requires CPU activity in the trace (default activities CPU+GPU).
  gap:    split the GPU kernel timeline where the GPU is idle > --gap-us (works
          for rocprofv3 and for traces without runtime events).
  anchor: a step starts at every kernel whose name matches --anchor (the first kernel of
          the decode graph, e.g. from a rocprofv3 attach trace that has no runtime events).
Per-kernel detail (--detail): for one analysed step (default the one with the median wall
time) step_kernels.csv lists every kernel in GPU start order with its duration, the GPU idle
gap before it (start minus the latest end of all earlier kernels of the step, any queue) and
its category; with --layer-anchor REGEX the step is cut into segments at every kernel matching
it (one per layer) and layers.csv gives each segment's kernel count, busy/idle time and
per-category time. A rocprofv3 trace's launch geometry and resources (workgroups = product over
x/y/z of ceil(grid / workgroup size), workgroup size, arch/accum VGPRs, SGPRs, static LDS and scratch bytes)
are kept as step_kernels.csv columns (empty for Chrome traces), and --symbol-geometry writes
symbol_geometry.csv: per kernel symbol, its workgroups inside the analysed steps and outside them
(before the first anchor / step, e.g. a phase's prefill), as min/median/max and launch counts.
--geometry-durations REGEX writes geometry_durations.csv: per rank, kernel symbol matching REGEX and workgroup count, the
launches inside the analysed steps and their duration (mean, p10, p50, p90 us), e.g. how a kernel's time follows its
grid (an attention launched one workgroup a query row: its time against the rows). --geometry-by-size keys those
launches by workgroup size too (a workgroup_size column in geometry_durations.csv and geometry_bins.csv), so one symbol
launched at one grid with two block sizes (a kernel at 4 and at 8 warps) gives a row each (GEOMETRY_BY_SIZE_RULE).
--geometry-context REGEX keys them by the grid of the latest launch of a symbol matching REGEX before each too (a
context_workgroups column), e.g. a kernel looping over row blocks in one program told apart by the rows of the call
before it (GEOMETRY_CONTEXT_RULE).
--window START:END keeps only kernels starting START..END s after the rank's
first kernel; --segment K [--segment-gap S] keeps the K-th stretch of GPU activity separated by
idle > S s (one client phase of a trace of a whole server run, e.g. -1 for the last request).
--geometry-rank-ratio N (with --geometry-durations) also writes geometry_rank_ratio.csv and a report section: the
same kernel at the same launch shape on every rank, each rank's p50 over the ranks' median p50 and per rank the
time-weighted mean ratio and its excess in us a rank-step, so a GPU slower at equal work is told from one that
carries more (GEOMETRY_RANK_RATIO_RULE).
--launch-runs SYMBOL_REGEX=JOIN_REGEX writes launch_runs.csv: per analysed step (--launch-runs-mark REGEX: only steps
holding a kernel matching it), the runs of launches of one symbol matching SYMBOL_REGEX with the same Y and Z workgroups
and only kernels matching JOIN_REGEX between them, pooled by symbol, Y, Z and the run's summed X workgroups: one call
that tiles its rows over several launches (the gfx950 indexer's qtile scorer: X = a tile's rows / 4, Y = its keys / 256,
a top-k select after each tile) read back as the call's shape.
--kernel-stats writes kernel_stats.csv: per kernel symbol over the analysed steps of every rank, the ranks, dispatches,
dispatches per rank-step, total us, the duration distribution per dispatch (mean, p10, p50, p90, max us) and the launch
geometry (workgroups min/median/max, workgroup size, VGPRs, LDS bytes of its most frequent shape; grid_wg_total the
workgroups of every dispatch with a geometry and ns_per_wg their time per workgroup), sorted by total time (two
engines' kernels side by side, e.g. the kernels that differ most between them).
--stats-context REGEX (with --kernel-stats) splits the row of every symbol matching REGEX by the kernels launched
before and after it on the same hardware queue in the step ("SYMBOL | prev=PREV | next=NEXT"; "-" at the step's
start or end), so one symbol that serves several tensors (an in-place RoPE launched before the attention, before the
indexer, after the output) gets one row per call site; --stats-step-mark REGEX (with --kernel-stats) splits every row by whether its step holds a kernel matching
REGEX (" | step=marked" / " | step=unmarked", e.g. prefill-carrying against decode-only steps), and each row's
dispatches_per_rank_step then counts only the rank-steps of its kind.
--step-excess REGEX writes step_excess.csv: per rank, the steps holding a kernel matching REGEX against the median of
the others (--step-excess-max-ms MS: steps of wall under MS on both sides), their summed wall, busy, idle and
per-category excess (STEP_EXCESS_RULE), e.g. a live rebalance's chunk rounds split into transfer, copies and idle.
--queue-stats writes queue_stats.csv: per rank, hardware queue (a rocprofv3 trace's Queue_Id; a Chrome trace's
kernel args.stream, else 0) and category over the analysed steps, the dispatches and their total us, and adds a report section with each rank's
queue count and, per category, the queues its dispatches ran on (e.g. whether a HIP graph's replays used one
hardware queue or several).
LDS (LDS_RULE): rocprofv3's kernel-trace CSV gives LDS_Block_Size, the kernel descriptor's static group segment
(.group_segment_fixed_size), not the dispatch's runtime size; the LDS a launch adds (HIP's dynamic shared memory, all
of a Triton or Gluon kernel's, whose descriptor says 0) is not in it. The column is therefore lds_static_bytes, and
lds_bytes (static + dynamic per workgroup) is filled only from --kernel-lds PATH (repeatable): a JSON object
{kernel symbol: bytes} or a Triton cache directory (each <hash>/<name>.json's "shared" plus its <name>.amdgcn's
.group_segment_fixed_size; a symbol cached with different sizes is left empty), empty for a kernel it does not name.
Outputs: steps.csv (incl. per-category us per step), top_kernels.csv, cross_rank.csv,
collective_wait.csv, report.md
"""
import argparse, csv, gzip, json, os, re, sqlite3, statistics, sys
from collections import Counter, defaultdict

GPU_CATS = {"kernel", "gpu_memcpy", "gpu_memset"}
LAUNCH_RE = re.compile(r"(hip|cuda)GraphLaunch", re.I)


def load_categories(path):
    d = json.load(open(path))
    pats = [(c["category"], re.compile(c["regex"], re.I)) for c in d["categories"]]
    return pats, d.get("default", "other")


def categorize(name, pats, default, cache):
    c = cache.get(name)
    if c is None:
        c = default
        for cat, rx in pats:
            if rx.search(name):
                c = cat
                break
        cache[name] = c
    return c


def rank_label(path, idx):
    m = re.search(r"(DP\d+-)?TP\d+", os.path.basename(path))
    return m.group(0) if m else f"r{idx}"


def load_chrome(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as f:
        d = json.load(f)
    evs = d["traceEvents"] if isinstance(d, dict) else d
    kernels, launches = [], []
    for e in evs:
        if e.get("ph") != "X":
            continue
        cat = e.get("cat", "")
        if cat in GPU_CATS:
            kernels.append((float(e["ts"]), float(e.get("dur", 0)), e.get("name", "?"),
                            (e.get("args") or {}).get("stream", 0)))
        elif LAUNCH_RE.search(e.get("name", "")):
            launches.append(float(e["ts"]))
    return {"main": (kernels, sorted(launches))}


GEOM_FIELDS = ("grid_wg", "wg_size", "vgpr", "accum_vgpr", "sgpr", "lds_static_bytes", "scratch_bytes")
LDS_RULE = ("lds_static_bytes is rocprofv3's LDS_Block_Size: the kernel descriptor's static group segment "
            "(.group_segment_fixed_size); a launch's dynamic LDS (all of a Triton or Gluon kernel's) is not traced, so "
            "such a kernel reads 0 there. lds_bytes is static + dynamic per workgroup from --kernel-lds (code-object and "
            "Triton metadata), empty when not given or not known for the kernel")
GEOMETRY_BY_SIZE_RULE = (
    "--geometry-by-size keys each --geometry-durations launch by its workgroup size (work-items, rocprofv3's "
    "Workgroup_Size_X*Y*Z) as well as its workgroups, so one symbol launched at one grid with two block sizes (a "
    "kernel at 4 and at 8 warps) gives one row per size")
GEOMETRY_RANK_RATIO_RULE = (
    "--geometry-rank-ratio N: over the --geometry-durations keys (symbol, workgroups, and workgroup size and context "
    "workgroups when keyed by them) that every rank launched at least N times inside its analysed steps, each rank's "
    "p50 duration over the median of the ranks' p50s (ratio, 1 = the ranks' median GPU); per rank the mean ratio "
    "weighted by each key's median p50 x median launches a rank-step (its time share), the median of its ratios over "
    "the keys (robust to a few shapes whose time follows rows inside one grid), and its excess: the sum over "
    "the keys of (its p50 - the median p50) x its own launches a rank-step, in us a rank-step. Equal shape is equal "
    "work only for a kernel whose time follows its grid, not its rows or context inside one grid, and not for a "
    "collective or a kernel overlapped by another stream (pick the regex accordingly)")
GEOMETRY_RANK_RATIO_TABLE_ROWS = 40  # --geometry-rank-ratio's report table: the shapes with the largest time share
GEOMETRY_CONTEXT_RULE = (
    "--geometry-context REGEX keys each --geometry-durations launch by the workgroups of the latest launch before it "
    "(GPU start order over every queue of the rank, inside the analysed steps, carried across steps) of a symbol "
    "matching REGEX; empty before the first such launch. A launch that matches both regexes is keyed by the context "
    "before it, then becomes the context")


def _amdgcn_static_lds(path):
    try:
        m = re.search(r"\.group_segment_fixed_size:\s*(\d+)", open(path, errors="replace").read())
    except OSError:
        return None
    return int(m.group(1)) if m else None


def kernel_lds(paths):
    """--kernel-lds: {kernel symbol: LDS bytes per workgroup, static + dynamic} from JSON maps and Triton cache
    directories (LDS_RULE); a symbol whose sources disagree maps to None."""
    seen = defaultdict(set)
    for path in paths:
        if os.path.isdir(path):
            for d in sorted(os.listdir(path)):
                sub = os.path.join(path, d)
                if not os.path.isdir(sub):
                    continue
                for fn in sorted(os.listdir(sub)):
                    if not fn.endswith(".json") or fn.startswith("__grp__"):
                        continue
                    try:
                        meta = json.load(open(os.path.join(sub, fn)))
                    except (OSError, ValueError):
                        continue
                    if not isinstance(meta, dict) or not isinstance(meta.get("shared"), int) or not meta.get("name"):
                        continue
                    static = _amdgcn_static_lds(os.path.join(sub, fn[:-5] + ".amdgcn")) or 0
                    seen[meta["name"]].add(static + meta["shared"])
        else:
            for name, v in json.load(open(path)).items():
                seen[name].add(None if v is None else int(v))
    return {name: (next(iter(v)) if len(v) == 1 else None) for name, v in seen.items()}


def lds_of(name, lds):
    """The joined lds_bytes of a kernel symbol ('' when unknown); a symbol with its argument list is looked up by
    its name before the first '(' too."""
    if not lds:
        return ""
    v = lds.get(name)
    if v is None:
        v = lds.get(re.sub(r"\(.*", "", name).strip())
    return "" if v is None else v


def _int(row, *names):
    for n in names:
        v = row.get(n)
        if v not in (None, ""):
            try:
                return int(float(v))
            except ValueError:
                pass
    return None


def rocprof_geometry(row):
    """(grid_wg, wg_size, vgpr, accum_vgpr, sgpr, lds_bytes, scratch_bytes) of a rocprofv3 kernel-trace row, or ()
    when the row has no geometry. rocprofv3 gives the grid in work-items per dimension."""
    wg = [_int(row, f"Workgroup_Size_{d}") for d in "XYZ"]
    gr = [_int(row, f"Grid_Size_{d}") for d in "XYZ"]
    if None in wg or None in gr:
        return ()
    n = 1
    for g, w in zip(gr, wg):
        n *= -(-g // max(1, w))
    return (n, wg[0] * wg[1] * wg[2], _int(row, "Arch_VGPR_Count", "VGPR_Count"), _int(row, "Accum_VGPR_Count"),
            _int(row, "SGPR_Count"), _int(row, "LDS_Block_Size", "Group_Segment_Size"),
            _int(row, "Scratch_Size", "Private_Segment_Size"))


def rocprof_axes(row):
    """(workgroups in X, Y, Z) of a rocprofv3 kernel-trace row (ceil(grid / workgroup size) per dimension; their
    product is rocprof_geometry's grid_wg), or () when the row has no geometry."""
    wg = [_int(row, f"Workgroup_Size_{d}") for d in "XYZ"]
    gr = [_int(row, f"Grid_Size_{d}") for d in "XYZ"]
    if None in wg or None in gr:
        return ()
    return tuple(-(-g // max(1, w)) for g, w in zip(gr, wg))


def axes(k):
    """A kernel tuple's workgroups per dimension (rocprof_axes), or () for a Chrome trace or a row without them."""
    return k[6] if len(k) > 6 and k[6] else ()


def launch_runs(ks, sym_rx, join_rx):
    """--launch-runs: the runs of one step's kernels (GPU start order): launches of symbols matching sym_rx with the
    same symbol and the same Y and Z workgroups, where every kernel between two of them matches join_rx (a call that
    tiles its rows over several launches, e.g. the gfx950 indexer's qtile scorer with a top-k select after each tile).
    Returns [(symbol, wg_y, wg_z, x workgroups summed over the run, launches, us)]."""
    runs, cur = [], None
    for k in ks:
        a = axes(k)
        if sym_rx.search(k[2]) and a:
            if cur is not None and cur[0] == k[2] and (cur[1], cur[2]) == (a[1], a[2]):
                cur[3] += a[0]
                cur[4] += 1
                cur[5] += k[1]
            else:
                if cur is not None:
                    runs.append(tuple(cur))
                cur = [k[2], a[1], a[2], a[0], 1, k[1]]
        elif cur is not None and not (join_rx and join_rx.search(k[2])):
            runs.append(tuple(cur))
            cur = None
    if cur is not None:
        runs.append(tuple(cur))
    return runs


def write_launch_runs(path, lruns, n_steps):
    """--launch-runs: launch_runs.csv, one row per (symbol, Y and Z workgroups, X workgroups summed over a run) pooled
    over every rank's analysed (with --launch-runs-mark: marked) steps: the runs, their launches and time (total us,
    us a run) and runs a step (n_steps: the steps the runs were taken from), rows by symbol, Y, then X."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kernel", "wg_y", "wg_z", "run_wg_x", "runs", "launches", "us_total", "us_per_run",
                    "runs_per_step"])
        for (name, wy, wz, wx), (n, nl, us) in sorted(lruns.items()):
            w.writerow([name, wy, wz, wx, n, nl, f"{us:.1f}", f"{us / n:.2f}", f"{n / max(1, n_steps):.4f}"])


def geom(k):
    """A kernel tuple's launch geometry (rocprof_geometry), or () for a Chrome trace or a row without it."""
    return k[4] if len(k) > 4 and k[4] else ()


def corr(k):
    """A kernel tuple's correlation ID (rocprofv3's Correlation_Id: the host API call the dispatch is booked to), or
    None for a Chrome trace or a row without it."""
    return k[5] if len(k) > 5 else None


def is_rocprof_csv(path):
    """Whether TRACE is a rocprofv3 CSV (.csv, or gzipped .csv.gz); anything else is read as a Chrome trace."""
    return path.endswith(".csv") or path.endswith(".csv.gz")


def open_csv(path):
    """A rocprofv3 CSV opened for csv.DictReader: a .gz one through gzip (text, newline=''), so a gzipped trace and
    its unpacked form read the same rows."""
    return gzip.open(path, "rt", newline="") if path.endswith(".gz") else open(path, newline="")


def load_rocprof_csv(path):
    ranks = defaultdict(list)
    with open_csv(path) as f:
        for row in csv.DictReader(f):
            name = row.get("Kernel_Name") or row.get("KernelName") or row.get("Name")
            s = row.get("Start_Timestamp") or row.get("BeginNs")
            t = row.get("End_Timestamp") or row.get("EndNs")
            if name is None or s is None or t is None:
                continue
            key = "agent" + (row.get("Agent_Id") or row.get("gpu-id") or row.get("Process_Id") or "0")
            s, t = int(s) / 1000.0, int(t) / 1000.0
            ranks[key].append((s, t - s, name, row.get("Queue_Id", 0), rocprof_geometry(row),
                               _int(row, "Correlation_Id"), rocprof_axes(row)))
    return {k: (v, []) for k, v in ranks.items()}


def clock_sample(path):
    """Bracket a BOOTTIME and Unix read by MONOTONIC reads, before launch or after finalization."""
    import time
    # Use the tightest of repeated reads so Python startup cannot dominate marker containment.
    sample = min(([time.monotonic_ns(), time.clock_gettime_ns(time.CLOCK_BOOTTIME),
                   time.time_ns(), time.monotonic_ns()] for _ in range(32)), key=lambda row: row[3]-row[0])
    with open(path, "x") as f:
        json.dump(sample, f)


def trace_clock(directory):
    """Return endpoints and bounds on BOOTTIME minus MONOTONIC, assuming no suspend."""
    samples = [json.loads((directory / name).read_text()) for name in ("before.json", "after.json")]
    for a, b, w, z in samples:
        if not all(type(t) is int and t > 0 for t in (a, b, w, z)) or z < a:
            raise ValueError("invalid trace clock bracket")
    lo = max(b - z for a, b, w, z in samples)
    hi = min(b - a for a, b, w, z in samples)
    if samples[0][3] >= samples[1][0] or lo > hi:
        raise ValueError("incompatible trace clock brackets")
    return samples, lo, hi


def rocpd_tables(db):
    """Resolve one process database, including builds with only UUID-suffixed physical tables."""
    db.execute("pragma temp_store=file")
    names = {r[0] for r in db.execute("select name from sqlite_master where type='table'")}
    suffixes = [n[len("rocpd_info_process"):] for n in names if n.startswith("rocpd_info_process")]
    if len(suffixes) != 1 or not re.fullmatch(r"[a-zA-Z0-9_-]*", suffixes[0]):
        raise ValueError("expected one RocPD process namespace")
    for name in ("info_process", "info_thread", "info_agent", "info_kernel_symbol", "string", "event",
                 "region", "graph_launch", "kernel_dispatch", "memory_copy", "hip_event"):
        table = "rocpd_" + name + suffixes[0]
        if table not in names:
            raise ValueError("missing RocPD table " + table)
        db.execute(f'create temp view p_{name} as select * from main."{table}"')
    [(key, pid)] = db.execute("select id,pid from p_info_process")
    return key, pid


def rocpd_index(db, key):
    """Index one finalized RocPD 3.0.4/5 process on scratch disk. Preserve duplicate and orphan correlations."""
    # rocpd convert exports event.stack_id as Correlation_Id. correlation_id is a separate field.
    db.row_factory = sqlite3.Row
    db.execute("pragma temp.cache_size=-32768")
    db.execute("""create temp table api as select r.id, t.tid, r.start, r.end, n.string fn, e.stack_id corr
        from p_region r left join p_info_thread t on t.id=r.tid and t.pid=r.pid
        left join p_event e on e.id=r.event_id left join p_string n on n.id=r.name_id
        where r.pid=? and n.string glob 'hip*'""", (key,))
    db.executescript("""
        create index temp.api_time on api(start);
        create index temp.api_corr on api(corr);
        create temp table activity(kind, id, tid, start integer, end integer, corr integer, agent, queue, stream, exec_id, node,
            dispatch, symbol, grid_x, grid_y, grid_z, block_x, block_y, block_z, bytes, src, dst, handle, source_queue, kernels);
    """)
    for table, kind, fields in (
        ("kernel_dispatch", "kernel", dict(agent="agent_id", stream="stream_id", exec_id="graph_exec_id",
            node="graph_node_id", dispatch="dispatch_id", symbol="kernel_id", grid_x="grid_size_x",
            grid_y="grid_size_y", grid_z="grid_size_z", block_x="workgroup_size_x", block_y="workgroup_size_y",
            block_z="workgroup_size_z")),
        ("memory_copy", "copy", dict(stream="stream_id", exec_id="graph_exec_id", node="graph_node_id",
            src="src_agent_id", dst="dst_agent_id", bytes="size", symbol="name_id")),
        ("hip_event", "event", dict(agent="agent_id", stream="stream_id", handle="hip_event_handle",
            source_queue="source_queue_id", symbol="name_id")),
        ("graph_launch", "graph", dict(agent="agent_id", exec_id="graph_exec_id", kernels="kernel_dispatch_count")),
    ):
        db.execute(f"""insert into activity(kind,id,tid,start,end,corr,queue,{",".join(fields)})
            select ?,r.id,t.tid,r.start,r.end,e.stack_id,r.queue_id,{",".join("r."+v for v in fields.values())}
            from p_{table} r left join p_info_thread t on t.id=r.tid and t.pid=r.pid
            left join p_event e on e.id=r.event_id where r.pid=?""", (kind, key))
    db.executescript("""
        create index temp.act_corr on activity(corr);
        create index temp.act_time on activity(start);
        create temp table extent as select max(end-start) longest from activity where kind in ('kernel','copy');
        create temp table orphan as select d.start,d.end,d.tid,d.kind from activity d
            where not exists(select 1 from api a where a.corr=d.corr and a.tid=d.tid and a.corr>0);
        create index temp.orphan_time on orphan(start);
        create temp table repeated as select corr from api group by corr having count(*)>1;
        create unique index temp.repeats on repeated(corr);
        create temp table dup_dispatch as select dispatch from activity where kind='kernel'
            group by dispatch having count(*)>1;
        create unique index temp.dispatch_ids on dup_dispatch(dispatch);
    """)
    return dict(db.execute("""select kind,count(*) from activity group by kind union all
        select 'duplicate_correlations',count(*) from repeated union all
        select 'unmatched_launch_apis',count(*) from api a where (fn like '%Launch%' or fn like 'hipMemcpy%')
          and not exists(select 1 from activity d where d.corr=a.corr and d.kind in ('kernel','copy')) union all
        select 'orphan_activities',count(*) from orphan"""))


def rocpd_calls(db, first, last):
    """HIP calls starting in the inclusive ns range, with all asynchronous children even after API return."""
    calls = {}
    for r in db.execute("""select a.*, b.corr is not null as duplicate from api a
        left join repeated b using(corr) where a.start between ? and ? order by a.start,a.id""", (first, last)):
        calls[r["id"]] = dict(r, children=[])
    for r in db.execute("""select a.id parent,d.*, coalesce(nullif(k.display_name,''),k.kernel_name,n.string) name,
        x.dispatch is not null as duplicate_dispatch from api a cross join activity d on d.corr=a.corr
        left join p_info_kernel_symbol k on d.kind='kernel' and d.symbol=k.id
        left join p_string n on d.kind!='kernel' and d.symbol=n.id
        left join dup_dispatch x on d.dispatch=x.dispatch where a.start between ? and ? order by d.start,d.id""",
                        (first, last)):
        calls[r["parent"]]["children"].append({k: v for k, v in dict(r).items() if v is not None})
    return list(calls.values())


def rocpd_link_error(api):
    """Validate one API's child identities independently of marker and activity timestamps."""
    children = api["children"]
    if type(api["corr"]) is not int or api["corr"] <= 0 or api["duplicate"]:
        return "ambiguous_api"
    if api["tid"] is None or any(r.get("tid") != api["tid"] for r in children):
        return "activity_thread"
    if any(r["duplicate_dispatch"] for r in children):
        return "duplicate_dispatch"
    work = [r for r in children if r["kind"] in ("kernel", "copy")]
    graphs = [r for r in children if r["kind"] == "graph"]
    if api["fn"].startswith("hipGraphLaunch"):
        if len(graphs) != 1 or graphs[0].get("kernels") != sum(r["kind"] == "kernel" for r in work):
            return "graph_count"
        executable = graphs[0].get("exec_id")
        if type(executable) is not int or executable <= 0:
            return "graph_identity"
        # SDK graph node IDs are zero-based, scoped to an invocation, not to the executable.
        nodes = set()
        for r in work:
            node = r.get("node")
            if r.get("exec_id") != executable or type(node) is not int or node < 0:
                return "graph_identity"
            if node in nodes:
                return "duplicate_node"
            nodes.add(node)
    elif graphs:
        return "unexpected_graph"
    elif any(r.get("exec_id") or r.get("node") for r in work):
        return "unlinked_graph"
    if not work and re.search("LaunchKernel|ModuleLaunch|LaunchCooperative|^hipGraphLaunch", api["fn"]):
        return "unmatched_launch_api"
    for r in work:
        if not r.get("name") or r.get("stream") is None:
            return "missing_stream_or_name"
        if r["kind"] == "kernel" and ("queue" not in r or "dispatch" not in r):
            return "kernel_identity"
        if r["kind"] == "copy" and not all(k in r for k in ("src", "dst", "bytes")):
            return "copy_identity"


def rocpd_residual(db, selected):
    """Stream kernel and copy IDs outside the selected API set, including broken parent links."""
    for r in db.execute("""select d.kind,d.id,d.tid,d.corr,d.start,d.end,d.dispatch,d.stream,d.queue,
            a.id api_id,a.fn,a.tid api_tid,b.corr is not null ambiguous
        from activity d left join repeated b on b.corr=d.corr
        left join api a on b.corr is null and a.corr=d.corr and d.corr>0
        where d.kind in ('kernel','copy') order by d.kind,d.id"""):
        if r["ambiguous"]:
            reason = "ambiguous_api"
        elif r["api_id"] is None:
            reason = "orphan_activity"
        elif r["api_tid"] is None or r["api_tid"] != r["tid"]:
            reason = "activity_thread"
        else:
            reason = selected.get(r["api_id"], "outside_selected_submissions")
        if reason:
            yield dict(r, reason=reason)


def rocpd_overlap(db, agent, first, last):
    """Process-local activity intersecting [first,last), independently of dispatch ownership."""
    return [dict(r) for r in db.execute("""select kind,start,end,stream,queue from activity
        where start>=?-(select longest from extent) and start<? and end>? and
        ((kind='kernel' and agent=?) or (kind='copy' and ? in (src,dst))) order by start""",
        (first, last, first, agent, agent))]


def busy_union(iv):
    tot, cur_s, cur_e = 0.0, None, None
    for s, e in sorted(iv):
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                tot += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        tot += cur_e - cur_s
    return tot


def split_steps(kernels, launches, mode, gap_us):
    kernels = sorted(kernels)
    if not kernels:
        return []
    steps = []
    if mode == "launch" and len(launches) >= 2:
        bounds = launches + [float("inf")]
        j = 0
        cur = []
        for k in kernels:
            while j + 1 < len(bounds) and k[0] >= bounds[j + 1]:
                if cur:
                    steps.append((bounds[j], cur))
                cur = []
                j += 1
            if k[0] >= bounds[0]:
                cur.append(k)
        if cur:
            steps.append((bounds[j], cur))
        return steps
    return [(seg[0][0], seg) for seg in activity_segments(kernels, gap_us)]


def split_anchor(kernels, rx, merge_us=0.0):
    """Steps opening at every kernel matching rx; an anchor less than merge_us after the last accepted one opens no
    step (one step's preparation matching rx twice, as kernel_components.py's parts files' anchor_merge_us)."""
    kernels = sorted(kernels)
    steps, cur = [], None
    for k in kernels:
        if rx.search(k[2]) and (cur is None or k[0] - cur[0][0] >= merge_us):
            if cur:
                steps.append((cur[0][0], cur))
            cur = [k]
        elif cur is not None:
            cur.append(k)
    if cur:
        steps.append((cur[0][0], cur))
    return steps


def activity_segments(kernels, gap_us):
    """Kernels split where the GPU is idle longer than gap_us (start minus the latest earlier end): the steps
    of --step-mode gap and the activity segments of --segment."""
    segs, cur, last_end = [], [], None
    for k in sorted(kernels):
        if last_end is not None and k[0] - last_end > gap_us:
            segs.append(cur)
            cur = []
        cur.append(k)
        last_end = k[0] + k[1] if last_end is None else max(last_end, k[0] + k[1])
    if cur:
        segs.append(cur)
    return segs


def kernel_rows(ks, pats, default, cache, layer_rx=None):
    """Kernels of one step in GPU start order: offset, duration, idle gap before (vs. the latest end of
    all earlier kernels, any queue), category and layer segment (cut at layer_rx matches; 0 = before
    the first match)."""
    rows, last_end, seg = [], None, 0
    t0 = min(k[0] for k in ks)
    for k in sorted(ks):
        if layer_rx is not None and layer_rx.search(k[2]):
            seg += 1
        gap = 0.0 if last_end is None else max(0.0, k[0] - last_end)
        rows.append(dict(offset_us=k[0] - t0, dur_us=k[1], gap_us=gap, name=k[2], queue=k[3],
                         cat=categorize(k[2], pats, default, cache), segment=seg,
                         geom=geom(k)))
        last_end = k[0] + k[1] if last_end is None else max(last_end, k[0] + k[1])
    return rows


def anchor_runs(kernels, anchor_rx, gap_us, min_n):
    """Runs of anchor start times (us): consecutive anchors less than gap_us apart, runs of at least min_n."""
    ts = sorted(k[0] for k in kernels if anchor_rx.search(k[2]))
    runs = []
    for t in ts:
        if runs and t - runs[-1][-1] < gap_us:
            runs[-1].append(t)
        else:
            runs.append([t])
    return [r for r in runs if len(r) >= min_n]


def anchor_run(kernels, anchor_rx, k, gap_us, min_n, label=""):
    """The kernels of the k-th anchor run: after the previous run's last anchor, before the next run's first."""
    runs = anchor_runs(kernels, anchor_rx, gap_us, min_n)
    first = min(x[0] for x in kernels)
    for i, r in enumerate(runs):
        print(f"[anchor-run] {label} {i}: {len(r)} anchors, {(r[0] - first) / 1e6:.4f}..{(r[-1] - first) / 1e6:.4f} s",
              file=sys.stderr)
    i = range(len(runs))[k]
    lo = runs[i - 1][-1] if i > 0 else float("-inf")
    hi = runs[i + 1][0] if i + 1 < len(runs) else float("inf")
    return [x for x in kernels if lo < x[0] < hi]


def segment_table(rows):
    """Per segment: kernel count, summed duration, summed idle gap, span and per-category duration."""
    segs = {}
    for r in rows:
        d = segs.setdefault(r["segment"], dict(n=0, dur=0.0, gap=0.0, start=r["offset_us"], end=0.0,
                                               cat=defaultdict(float), cat_n=defaultdict(int)))
        d["n"] += 1
        d["dur"] += r["dur_us"]
        d["cat"][r["cat"]] += r["dur_us"]
        d["cat_n"][r["cat"]] += 1
        d["gap"] += r["gap_us"]
        d["end"] = max(d["end"], r["offset_us"] + r["dur_us"])
    return segs


def med(xs):
    return statistics.median(xs) if xs else 0.0


def main():
    if sys.argv[1:2] == ["--clock-sample"]:
        parser = argparse.ArgumentParser(description=clock_sample.__doc__)
        parser.add_argument("--clock-sample", required=True)
        return clock_sample(parser.parse_args().clock_sample)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("traces", nargs="+")
    ap.add_argument("--categories", required=True,
                    help='ordered kernel-name map {"categories": [{"category", "regex"}], "default"}')
    ap.add_argument("--out", required=True)
    ap.add_argument("--step-mode", choices=["launch", "gap", "anchor"], default="launch")
    ap.add_argument("--anchor", help="regex of the first kernel of a step (--step-mode anchor)")
    ap.add_argument("--layer-anchor", help="regex of the first kernel of a layer (segments in --detail)")
    ap.add_argument("--window", help="START:END seconds after a rank's first kernel; only kernels starting inside")
    ap.add_argument("--segment", type=int,
                    help="keep only the K-th activity segment (Python index, -1 = last) of a rank's kernels, segments "
                         "separated by GPU idle > --segment-gap s (one client phase of a whole-server trace)")
    ap.add_argument("--segment-gap", type=float, default=0.5)
    ap.add_argument("--anchor-run", type=int,
                    help="(--step-mode anchor) keep only the K-th run of anchors (Python index, -1 = last): anchors "
                         "less than --anchor-run-gap ms apart, at least --anchor-run-min of them (one request's "
                         "decode, when the GPU never idles between requests); kept are the kernels after the previous "
                         "run's last anchor (its partial step, then e.g. this run's prefill) up to the next run's "
                         "first anchor; the runs are listed on stderr")
    ap.add_argument("--anchor-run-gap", type=float, default=30.0)
    ap.add_argument("--anchor-run-min", type=int, default=3)
    ap.add_argument("--detail", action="store_true", help="write step_kernels.csv and layers.csv for one step")
    ap.add_argument("--detail-step", type=int, help="index of the analysed step to detail (default: median wall)")
    ap.add_argument("--detail-steps",
                    help="also write one DIR/detail/step_kernels-<rank>-<step>.csv (step_kernels.csv columns) per "
                    "selected step: 'all', 'match:REGEX' (every analysed step with a kernel matching REGEX) or "
                    "comma-separated step indices; DIR/detail/index.csv lists them (rank, step, file, wall, kernels, "
                    "start_utc with --clock-offset)")
    ap.add_argument("--detail-grid", metavar="REGEX",
                    help="with --detail-steps: detail/index.csv's grid_match is the largest workgroup count of the "
                    "step's kernels matching REGEX (a kernel launched one workgroup per token gives an extend round's "
                    "token count where the server log cannot be matched to the step; the largest, as the same "
                    "kernel may also run on the step's decode rows)")
    ap.add_argument("--clock-offset", type=float,
                    help="seconds to add to a rocprofv3 timestamp (ns of the host's CLOCK_BOOTTIME) for UNIX time "
                    "(time.time() - time.clock_gettime(time.CLOCK_BOOTTIME) on the traced host): adds start_utc "
                    "to steps.csv, to match steps with a server log's timestamps")
    ap.add_argument("--symbol-geometry", action="store_true",
                    help="write symbol_geometry.csv: workgroups per kernel symbol inside the analysed steps and outside "
                         "them (kernels before the first step, e.g. the prefill of a phase)")
    ap.add_argument("--geometry-durations", metavar="REGEX",
                    help="write geometry_durations.csv: per rank, kernel symbol matching REGEX and workgroup count, "
                         "the launches inside the analysed steps and their duration (mean, p10, p50, p90 us)")
    ap.add_argument("--geometry-by-size", action="store_true",
                    help="with --geometry-durations: key each launch by its workgroup size (work-items) too, a "
                         "workgroup_size column after workgroups in geometry_durations.csv and after kernel in "
                         "geometry_bins.csv: two launch configurations of one symbol at the same grid (a kernel at "
                         "4 and at 8 warps) are kept apart (GEOMETRY_BY_SIZE_RULE)")
    ap.add_argument("--geometry-context", metavar="REGEX",
                    help="with --geometry-durations: key each launch also by the workgroups of the latest launch "
                         "before it (GPU start order, same rank, inside the analysed steps) of a symbol matching REGEX, "
                         "a context_workgroups column (empty before the first): a kernel whose grid does not follow "
                         "its rows (a loop over row blocks in one program) is told apart by the grid of a sibling "
                         "launched with the same rows (GEOMETRY_CONTEXT_RULE)")
    ap.add_argument("--geometry-bins", metavar="NAME=LO-HI[,NAME=LO-HI...]",
                    help="with --geometry-durations, also write geometry_bins.csv: per kernel symbol and named bin "
                         "of workgroup counts [LO, HI] (inclusive), the launches of every rank pooled, their "
                         "workgroups mean and their duration (mean, p10, p50, p90 us), e.g. a one-workgroup-a-row "
                         "kernel's launches near a row count")
    ap.add_argument("--geometry-rank-ratio", type=int, metavar="N",
                    help="with --geometry-durations, also write geometry_rank_ratio.csv and a report section: per "
                         "launch shape every rank launched at least N times, each rank's p50 over the ranks' median "
                         "p50, and per rank the time-weighted mean ratio and its excess in us a rank-step "
                         "(GEOMETRY_RANK_RATIO_RULE)")
    ap.add_argument("--launch-runs", metavar="SYMBOL_REGEX=JOIN_REGEX",
                    help="write launch_runs.csv: per step, the runs of launches of a symbol matching SYMBOL_REGEX with "
                         "the same Y and Z workgroups and only kernels matching JOIN_REGEX between them (one call "
                         "tiled over several launches: X workgroups summed over the run), pooled over every rank's "
                         "analysed steps by symbol, Y, Z and summed X (launch_runs); JOIN_REGEX may be empty")
    ap.add_argument("--launch-runs-mark", metavar="REGEX",
                    help="with --launch-runs: take runs only from steps holding a kernel matching REGEX (e.g. "
                         "prefill-carrying steps)")
    ap.add_argument("--kernel-stats", action="store_true",
                    help="write kernel_stats.csv: per kernel symbol over every rank's analysed steps, dispatches, total, "
                         "duration distribution (mean/p10/p50/p90/max us) and launch geometry")
    ap.add_argument("--stats-context", metavar="REGEX",
                    help="with --kernel-stats: split the rows of symbols matching REGEX by the previous and next "
                         "kernels on the same hardware queue in the step ('SYMBOL | prev=PREV | next=NEXT')")
    ap.add_argument("--stats-step-mark", metavar="REGEX",
                    help="with --kernel-stats: split every row by whether its step holds a kernel matching REGEX "
                         "(' | step=marked' / ' | step=unmarked'); dispatches per rank-step count that kind's steps")
    ap.add_argument("--step-excess", metavar="REGEX",
                    help="step_excess.csv and a report section (STEP_EXCESS_RULE): per rank, the steps holding a kernel "
                         "matching REGEX (an op some steps carry, e.g. a live rebalance's RCCL transfer) against the "
                         "median of the other steps: their summed wall, busy, idle and per-category excess")
    ap.add_argument("--step-excess-max-ms", type=float, metavar="MS",
                    help="--step-excess: only steps of wall under MS on either side (e.g. decode-only rounds, the "
                         "prompt-carrying ones left out)")
    ap.add_argument("--queue-stats", action="store_true",
                    help="write queue_stats.csv: dispatches and us per rank, hardware queue and category")
    ap.add_argument("--kernel-lds", action="append", default=[], metavar="PATH",
                    help="LDS bytes per workgroup (static + dynamic) by kernel symbol: a JSON object or a Triton cache "
                         "directory (repeatable); fills the lds_bytes column (LDS_RULE: the trace has the static size only)")
    ap.add_argument("--gap-us", type=float, default=300.0)
    ap.add_argument("--anchor-merge-us", type=float, default=0.0,
                    help="(--step-mode anchor) an anchor less than this many us after the last accepted one opens no "
                         "step (a step's preparation matching --anchor twice, e.g. TokenSpeed's parts file's "
                         "anchor_merge_us 1000)")
    ap.add_argument("--trace-windows", metavar="SPEC",
                    help="cut each rank's kernels into rocprofv3 collection windows (start-to-start gaps over "
                         "--window-gap s), keep the windows SPEC names ('all', or indices and ranges such as 0-23,25, "
                         "numbered per rank in time order) and split steps inside each window: a step's wall runs to "
                         "the next step of its window and each window's last, unclosed step is dropped (--skip-steps "
                         "is not applied)")
    ap.add_argument("--window-gap", type=float, default=1.0, help="seconds between collection windows (--trace-windows)")
    ap.add_argument("--pass-kind", action="append", default=[], metavar="KIND=REGEX",
                    help="kind of pass (step), repeatable and ordered: a step holding a kernel matching REGEX is KIND "
                         "(the first that matches), else --pass-kind-default; adds a kind column to steps.csv")
    ap.add_argument("--pass-kind-default", default="other", help="kind of a step no --pass-kind matches")
    ap.add_argument("--pass-kind-joint-us", type=float,
                    help="type passes jointly over the ranks: a default-kind step takes the first --pass-kind of a "
                         "peer rank's step that opens within this many us of it (a DP rank with no prompt of its own "
                         "in a peer's prompt step runs that step's exchanges and length)")
    ap.add_argument("--pass-kind-absent", action="append", default=[], metavar="KIND=REGEX",
                    help="a step is --pass-kind KIND only if no kernel of it matches REGEX (e.g. vLLM's prefill-only "
                         "step: a prefill preparation and no _rejection_kernel)")
    ap.add_argument("--pass-kind-joint-as", metavar="KIND",
                    help="with --pass-kind-joint-us: the kind a jointly typed step takes, whatever its peer's (e.g. a "
                         "peer's prefill-only step makes a decode rank's step prefill-carrying)")
    ap.add_argument("--pass-busy", action="store_true",
                    help="write pass_busy.csv, pass_gaps.csv and pass_top_gaps.csv (PASS_BUSY_RULE): per rank and "
                         "kind of pass, wall, GPU span, busy (kernel union), idle inside the span and before the next "
                         "pass, idle by gap size (--gap-classes), exchange time (--pass-collective) and launch mode "
                         "(dispatches sharing a correlation ID: a graph replay's), and the idle gap sites")
    ap.add_argument("--pass-segments", action="store_true",
                    help="with --pass-busy: also write pass_segments.csv, every graph segment start (the first "
                         "dispatch of a correlation ID shared by several dispatches) keyed by the dispatch issued just "
                         "before it and its queue and the segment's first dispatch and its queue, with starts and idle "
                         "ms a pass: what sets a replay's segment count")
    ap.add_argument("--segment-group", action="append", metavar="NAME=REGEX",
                    help="with --pass-segments (repeatable, in order): also write pass_segment_groups.csv, each segment "
                         "start's 'PREVIOUS>FIRST' kernel pair booked to the first group whose REGEX searches it (else "
                         "'other'), with starts and idle ms a pass per kind of pass and group")
    ap.add_argument("--gap-classes", default="10,100,1000",
                    help="us edges of the idle-gap size classes of --pass-busy (default 10,100,1000)")
    ap.add_argument("--pass-collective", metavar="REGEX",
                    help="with --pass-busy: kernels whose GPU time is an exchange or collective (it holds the wait for "
                         "the last peer), reported apart from the other busy time")
    ap.add_argument("--skip-steps", type=int, default=1, help="drop first/last N steps (partial)")
    ap.add_argument("--top", type=int, default=30)
    a = ap.parse_args()
    a.lds = kernel_lds(a.kernel_lds)
    if a.step_mode == "anchor" and not a.anchor:
        ap.error("--step-mode anchor needs --anchor")
    if a.pass_segments and not a.pass_busy:
        ap.error("--pass-segments needs --pass-busy")
    if a.segment_group and not a.pass_segments:
        ap.error("--segment-group needs --pass-segments")
    for g in a.segment_group or []:
        if "=" not in g or not g.split("=", 1)[0]:
            ap.error(f"--segment-group {g!r}: give NAME=REGEX")
    if a.pass_busy and not a.pass_kind:
        ap.error("--pass-busy splits by kind of pass: give --pass-kind")
    if a.pass_kind_joint_us is not None and not a.pass_kind:
        ap.error("--pass-kind-joint-us needs --pass-kind")
    if (a.geometry_by_size or a.geometry_context) and not a.geometry_durations:
        ap.error("--geometry-by-size and --geometry-context key --geometry-durations launches: give "
                 "--geometry-durations too")
    if a.geometry_rank_ratio is not None and not a.geometry_durations:
        ap.error("--geometry-rank-ratio compares --geometry-durations launches: give --geometry-durations too")
    if a.geometry_rank_ratio is not None and a.geometry_rank_ratio < 1:
        ap.error("--geometry-rank-ratio N needs N >= 1")
    if (a.stats_context or a.stats_step_mark) and not a.kernel_stats:
        ap.error("--stats-context and --stats-step-mark split --kernel-stats rows: give --kernel-stats too")
    if a.launch_runs_mark and not a.launch_runs:
        ap.error("--launch-runs-mark selects --launch-runs steps: give --launch-runs too")
    lr_rx = lr_join = None
    if a.launch_runs:
        sym, sep, join = a.launch_runs.partition("=")
        if not sep or not sym:
            ap.error("--launch-runs takes SYMBOL_REGEX=JOIN_REGEX")
        lr_rx, lr_join = re.compile(sym), (re.compile(join) if join else None)
    lr_mark = re.compile(a.launch_runs_mark) if a.launch_runs_mark else None
    lruns = defaultdict(lambda: [0, 0, 0.0])  # --launch-runs: (symbol, wg_y, wg_z, run wg_x) -> runs, launches, us
    lr_steps = 0
    anchor_rx = re.compile(a.anchor) if a.anchor else None
    layer_rx = re.compile(a.layer_anchor) if a.layer_anchor else None
    context_rx = re.compile(a.stats_context) if a.stats_context else None
    mark_rx = re.compile(a.stats_step_mark) if a.stats_step_mark else None
    mark_steps = {"marked": 0, "unmarked": 0}
    pats, default = load_categories(a.categories)
    cats = [c for c, _ in pats] + [default]
    os.makedirs(a.out, exist_ok=True)
    cache = {}
    per_rank = {}  # rank -> list of step dicts
    geo = defaultdict(lambda: defaultdict(lambda: {"in": [], "out": []}))  # rank -> symbol -> workgroups
    # --geometry-durations: rank -> (symbol, workgroups, workgroup size or None, context workgroups or None) -> us
    gdur = defaultdict(lambda: defaultdict(list))
    gdur_steps = {}  # rank -> the steps gdur's launches were gathered over (--geometry-rank-ratio's launches a step)
    gdur_rx = re.compile(a.geometry_durations) if a.geometry_durations else None
    gctx_rx = re.compile(a.geometry_context) if a.geometry_context else None
    kern_tot = defaultdict(lambda: defaultdict(lambda: [0.0, 0]))
    # --kernel-stats: symbol -> dispatches (geo_us: the time of the dispatches with a geometry)
    kstats = defaultdict(lambda: {"dur": [], "geo": [], "ranks": set(), "geo_us": 0.0})
    qstats = defaultdict(lambda: defaultdict(lambda: [0, 0.0]))  # --queue-stats: rank -> (queue, category) -> n, us
    for i, p in enumerate(a.traces):
        data = load_rocprof_csv(p) if is_rocprof_csv(p) else load_chrome(p)
        for sub, (kernels, launches) in data.items():
            rk = rank_label(p, i) if sub == "main" else f"{rank_label(p, i)}:{sub}"
            if a.window and kernels:
                w0, w1 = (float(x) for x in a.window.split(":"))
                first = min(k[0] for k in kernels)
                kernels = [k for k in kernels if w0 * 1e6 <= k[0] - first <= w1 * 1e6]
            if a.segment is not None and kernels:
                kernels = activity_segments(kernels, a.segment_gap * 1e6)[a.segment]
            if a.anchor_run is not None and kernels and anchor_rx:
                kernels = anchor_run(kernels, anchor_rx, a.anchor_run, a.anchor_run_gap * 1e3, a.anchor_run_min, rk)
            mode = a.step_mode if (launches or a.step_mode == "anchor") else "gap"
            nexts = None
            if a.trace_windows is not None:
                steps, nexts = windowed_steps(kernels, a.trace_windows, a.window_gap,
                                              lambda ks: split_anchor(ks, anchor_rx, a.anchor_merge_us)
                                              if mode == "anchor" else split_steps(ks, launches, mode, a.gap_us))
            elif mode == "anchor":
                steps = split_anchor(kernels, anchor_rx, a.anchor_merge_us)
            else:
                steps = split_steps(kernels, launches, mode, a.gap_us)
            if a.symbol_geometry:
                t_first = steps[0][1][0][0] if steps else float("inf")
                for k in kernels:
                    if geom(k) and k[0] < t_first:
                        geo[rk][k[2]]["out"].append(geom(k)[0])
                for _t0, ks in steps[a.skip_steps:len(steps) - a.skip_steps] if a.skip_steps else steps:
                    for k in ks:
                        if geom(k):
                            geo[rk][k[2]]["in"].append(geom(k)[0])
            if gdur_rx:
                ctx = None
                gsteps = steps[a.skip_steps:len(steps) - a.skip_steps] if a.skip_steps else steps
                gdur_steps[rk] = len(gsteps)
                for _t0, ks in gsteps:
                    for k in sorted(ks, key=lambda k: k[0]) if gctx_rx else ks:
                        if geom(k) and gdur_rx.search(k[2]):
                            size = geom(k)[1] if a.geometry_by_size else None
                            gdur[rk][(k[2], geom(k)[0], size, ctx)].append(k[1])
                        if gctx_rx and geom(k) and gctx_rx.search(k[2]):
                            ctx = geom(k)[0]
            if a.skip_steps and len(steps) > 2 * a.skip_steps and nexts is None:
                steps = steps[a.skip_steps:-a.skip_steps]
            out = []
            for idx, (t0, ks) in enumerate(steps):
                if lr_rx and (lr_mark is None or any(lr_mark.search(k[2]) for k in ks)):
                    lr_steps += 1
                    for name, wy, wz, wx, nl, us in launch_runs(sorted(ks, key=lambda k: k[0]), lr_rx, lr_join):
                        e = lruns[(name, wy, wz, wx)]
                        e[0] += 1
                        e[1] += nl
                        e[2] += us
                keys = stats_keys(ks, context_rx, mark_rx) if a.kernel_stats else None
                if a.kernel_stats and mark_rx:
                    mark_steps["marked" if any(mark_rx.search(k[2]) for k in ks) else "unmarked"] += 1
                gs = min(k[0] for k in ks)
                ge = max(k[0] + k[1] for k in ks)
                busy = busy_union([(k[0], k[0] + k[1]) for k in ks])
                cat_t = defaultdict(float)
                coll = []
                for ki, k in enumerate(ks):
                    c = categorize(k[2], pats, default, cache)
                    cat_t[c] += k[1]
                    kern_tot[rk][k[2]][0] += k[1]
                    kern_tot[rk][k[2]][1] += 1
                    if a.queue_stats:
                        q = qstats[rk][(str(k[3]), c)]
                        q[0] += 1
                        q[1] += k[1]
                    if a.kernel_stats:
                        e = kstats[keys[ki]]
                        e["dur"].append(k[1])
                        e["ranks"].add(rk)
                        if geom(k):
                            e["geo"].append(geom(k))
                            e["geo_us"] += k[1]
                    if c in ("collective_comm", "moe_dispatch", "moe_combine"):
                        coll.append((c, k[2], k[1]))
                out.append(dict(step=idx, start_us=t0, gpu_span_us=ge - gs, busy_us=busy,
                                n_kernels=len(ks), cat=cat_t, coll=coll, gpu_start=gs, gpu_end=ge,
                                mode=mode, kernels=ks))
            # wall time per step = distance between consecutive step starts (--trace-windows: to the next step of the
            # same collection window, nexts; a window's last, unclosed step is not kept)
            for j in range(len(out)):
                if nexts is not None:
                    out[j]["wall_us"] = nexts[j][0] - out[j]["start_us"]
                    out[j]["next_start"], out[j]["next_kernel"], out[j]["window"] = nexts[j]
                elif j + 1 < len(out):
                    out[j]["wall_us"] = out[j + 1]["start_us"] - out[j]["start_us"]
                else:
                    out[j]["wall_us"] = out[j]["gpu_end"] - out[j]["start_us"]
                out[j]["idle_us"] = max(0.0, out[j]["wall_us"] - out[j]["busy_us"])
            per_rank[rk] = out
    ranks = sorted(per_rank)
    if a.pass_kind:
        type_passes(per_rank, a.pass_kind, a.pass_kind_default, a.pass_kind_joint_us, a.pass_kind_absent,
                    a.pass_kind_joint_as)
    with open(os.path.join(a.out, "steps.csv"), "w", newline="") as f:
        w = csv.writer(f)
        utc = a.clock_offset is not None
        w.writerow(["rank", "step", "mode", "wall_us", "gpu_span_us", "busy_us", "idle_us", "n_kernels"] + cats
                   + (["start_utc"] if utc else []) + (["kind"] if a.pass_kind else []))
        for rk in ranks:
            for s in per_rank[rk]:
                w.writerow([rk, s["step"], s["mode"], f"{s['wall_us']:.1f}", f"{s['gpu_span_us']:.1f}", f"{s['busy_us']:.1f}",
                            f"{s['idle_us']:.1f}", s["n_kernels"]] + [f"{s['cat'].get(c, 0.0):.1f}" for c in cats]
                           + ([utc_iso(s["start_us"], a.clock_offset)] if utc else [])
                           + ([s["kind"]] if a.pass_kind else []))
    with open(os.path.join(a.out, "top_kernels.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rank", "kernel", "category", "total_us", "count", "us_per_step"])
        for rk in ranks:
            n = max(1, len(per_rank[rk]))
            for name, (t, c) in sorted(kern_tot[rk].items(), key=lambda x: -x[1][0])[: a.top]:
                w.writerow([rk, name, categorize(name, pats, default, cache), f"{t:.1f}", c, f"{t / n:.1f}"])
    # cross-rank medians
    rows = []
    for c in ["wall_us", "busy_us", "idle_us", "n_kernels"] + cats:
        row = [c]
        for rk in ranks:
            st = per_rank[rk]
            vals = [s[c] if c in s else s["cat"].get(c, 0.0) for s in st]
            row.append(med(vals))
        rows.append(row)
    with open(os.path.join(a.out, "cross_rank.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric_median_per_step"] + ranks)
        for r in rows:
            w.writerow([r[0]] + [f"{v:.1f}" for v in r[1:]])
    # collective wait: align step k across ranks; per comm category, min across ranks ~ transfer
    wait_rows = []
    nsteps = min((len(per_rank[r]) for r in ranks), default=0)
    for c in ("collective_comm", "moe_dispatch", "moe_combine"):
        per_r = {rk: [] for rk in ranks}
        mins = []
        for k in range(nsteps):
            vals = {rk: per_rank[rk][k]["cat"].get(c, 0.0) for rk in ranks}
            m = min(vals.values())
            mins.append(m)
            for rk in ranks:
                per_r[rk].append(vals[rk] - m)
        wait_rows.append([c, f"{med(mins):.1f}"] + [f"{med(per_r[rk]):.1f}" for rk in ranks])
    with open(os.path.join(a.out, "collective_wait.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["category", "median_min_across_ranks_us(~transfer)"] + [f"excess_{rk}(~wait)" for rk in ranks])
        w.writerows(wait_rows)
    # markdown
    L = ["# Decode-step breakdown", "", f"traces: {len(a.traces)}; ranks: {', '.join(ranks)}; steps analysed per rank: "
         + ", ".join(f"{rk}={len(per_rank[rk])}({per_rank[rk][0]['mode'] if per_rank[rk] else '-'})" for rk in ranks), "",
         "## Median per step (us)", "", "| metric | " + " | ".join(ranks) + " |", "|---|" + "---|" * len(ranks)]
    for r in rows:
        if r[0] in cats and all(v == 0 for v in r[1:]):
            continue
        L.append(f"| {r[0]} | " + " | ".join(f"{v:.1f}" for v in r[1:]) + " |")
    L += ["", "Sanity: busy/wall ratio per rank: " + ", ".join(
        f"{rk}={(med([s['busy_us'] for s in per_rank[rk]]) / max(1e-9, med([s['wall_us'] for s in per_rank[rk]]))):.2f}" for rk in ranks),
          "", "## Communication time split (step k aligned across ranks)", "",
          "| category | min across ranks (~transfer) | " + " | ".join(f"excess {rk} (~wait)" for rk in ranks) + " |",
          "|---|---|" + "---|" * len(ranks)]
    for r in wait_rows:
        L.append("| " + " | ".join(r) + " |")
    L += ["", f"## Top {a.top} kernels per rank", ""]
    for rk in ranks:
        n = max(1, len(per_rank[rk]))
        L += [f"### {rk}", "", "| kernel | category | us/step | count/step |", "|---|---|---|---|"]
        for name, (t, c) in sorted(kern_tot[rk].items(), key=lambda x: -x[1][0])[: a.top]:
            L.append(f"| `{name[:90]}` | {categorize(name, pats, default, cache)} | {t / n:.1f} | {c / n:.1f} |")
        L.append("")
    if a.symbol_geometry:
        write_symbol_geometry(os.path.join(a.out, "symbol_geometry.csv"), geo, ranks)
    if gdur_rx:
        write_geometry_durations(os.path.join(a.out, "geometry_durations.csv"), gdur, ranks, a.geometry_by_size,
                                 bool(gctx_rx))
        if a.geometry_bins:
            write_geometry_bins(os.path.join(a.out, "geometry_bins.csv"), gdur, ranks,
                                parse_geometry_bins(a.geometry_bins), a.geometry_by_size, bool(gctx_rx))
        if a.geometry_rank_ratio is not None:
            L += write_geometry_rank_ratio(os.path.join(a.out, "geometry_rank_ratio.csv"), gdur, ranks,
                                           {rk: gdur_steps.get(rk, 0) for rk in ranks}, a.geometry_rank_ratio)
    if lr_rx:
        write_launch_runs(os.path.join(a.out, "launch_runs.csv"), lruns, lr_steps)
    if a.kernel_stats:
        write_kernel_stats(os.path.join(a.out, "kernel_stats.csv"), kstats, sum(len(per_rank[rk]) for rk in ranks),
                           a.lds, mark_steps if mark_rx else None, suffixed=bool(context_rx or mark_rx))
    if a.queue_stats:
        L += write_queue_stats(os.path.join(a.out, "queue_stats.csv"), qstats, ranks, cats)
    if a.step_excess:
        L += write_step_excess(os.path.join(a.out, "step_excess.csv"), per_rank, ranks, cats, a.step_excess,
                               a.step_excess_max_ms)
    if a.pass_busy:
        L += write_pass_busy(a, per_rank, ranks)
    if a.detail:
        L += write_detail(a, per_rank, ranks, pats, default, cache, cats, layer_rx)
    if a.detail_steps:
        L += write_detail_steps(a, per_rank, ranks, pats, default, cache, layer_rx)
    open(os.path.join(a.out, "report.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L[:40]))


def index_set(spec, n):
    """The indices SPEC names among n ('all', or comma-separated indices and inclusive ranges such as 0-23,25), in
    order, those below n only."""
    if spec == "all":
        return list(range(n))
    out = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        lo, _, hi = part.partition("-")
        out += [i for i in range(int(lo), int(hi or lo) + 1) if i < n and i not in out]
    return out


def collection_windows(kernels, gap_s):
    """A rank's kernels cut into rocprofv3 collection windows: start-to-start gaps over gap_s s (kernel_components.py's
    split_windows)."""
    out, cur = [], []
    for k in sorted(kernels):
        if cur and k[0] - cur[-1][0] > gap_s * 1e6:
            out.append(cur)
            cur = []
        cur.append(k)
    if cur:
        out.append(cur)
    return out


def windowed_steps(kernels, spec, gap_s, split):
    """--trace-windows: steps split inside each kept collection window by split(kernels) -> [(t0, kernels)]; a step's
    next is the following step of its window, so a window's last (unclosed) step is dropped. Returns (steps, nexts)
    with nexts[j] = (next step's start, its first kernel, window index)."""
    wins = collection_windows(kernels, gap_s)
    print(f"[trace-windows] {len(wins)} collection windows: kept {index_set(spec, len(wins))}; kernels per window "
          + ",".join(str(len(w)) for w in wins), file=sys.stderr)
    steps, nexts = [], []
    for wi in index_set(spec, len(wins)):
        ws = split(wins[wi])
        for j in range(len(ws) - 1):
            steps.append(ws[j])
            nk = min(ws[j + 1][1])
            nexts.append((ws[j + 1][0], nk[2], wi))
    return steps, nexts


def type_passes(per_rank, kinds, default, joint_us=None, absent=(), joint_as=None):
    """Each step's kind: the first --pass-kind KIND=REGEX whose REGEX a kernel of the step matches and whose
    --pass-kind-absent KIND=REGEX (if any) none matches, else default; with joint_us, a default-kind step takes the
    first kind (in --pass-kind order; joint_as instead when given) of a peer rank's step that opens within joint_us us
    of it ('kind_own' keeps the step's own kind)."""
    rules = []
    nots = {}
    for spec in absent:
        k, _, rx = spec.partition("=")
        nots[k] = re.compile(rx)
    for spec in kinds:
        k, _, rx = spec.partition("=")
        rules.append((k, re.compile(rx)))
    order = {k: i for i, (k, _rx) in enumerate(rules)}

    def holds(k, rx, ks):
        return any(rx.search(x[2]) for x in ks) and not (k in nots and any(nots[k].search(x[2]) for x in ks))

    for steps in per_rank.values():
        for s in steps:
            s["kind_own"] = next((k for k, rx in rules if holds(k, rx, s["kernels"])), default)
            s["kind"] = s["kind_own"]
    if joint_us is None:
        return
    import bisect
    marked = {rk: sorted((s["start_us"], order[s["kind_own"]]) for s in steps if s["kind_own"] != default)
              for rk, steps in per_rank.items()}
    for rk, steps in per_rank.items():
        for s in steps:
            if s["kind_own"] != default:
                continue
            best = None
            for prk, ms in marked.items():
                if prk == rk or not ms:
                    continue
                i = bisect.bisect_left(ms, (s["start_us"] - joint_us, -1))
                while i < len(ms) and ms[i][0] <= s["start_us"] + joint_us:
                    best = ms[i][1] if best is None else min(best, ms[i][1])
                    i += 1
            if best is not None:
                s["kind"] = joint_as or rules[best][0]


PASS_BUSY_RULE = (
    "PASS_BUSY_RULE: a pass runs from its first kernel's start to the next pass's first kernel's start (wall; "
    "--trace-windows keeps only passes whose next pass is in the same collection window). GPU busy is the union of "
    "the pass's kernel intervals on all of the rank's queues, clipped to the wall; idle = wall - busy, split into the "
    "idle inside the GPU span (first start to last end) and the tail before the next pass, and into gaps (maximal "
    "intervals with no kernel running) by size class (--gap-classes us edges). Exchange time is the union of the "
    "kernels matching --pass-collective: busy time that holds the wait for the last peer, so it is reported apart. "
    "Launch mode is read from rocprofv3's Correlation_Id: the dispatches of one host API call share it, so a "
    "dispatch whose ID is shared by another dispatch of the pass came from one call that issued several kernels "
    "(a captured graph's replay, issued segment by segment) and a dispatch with an ID of its own from one launch "
    "call (kernel by kernel from the host); a gap is booked by what ends it: a host launch, the first dispatch of a "
    "graph segment, a dispatch inside a segment, or (tail) the next pass; a kind is 'graph replay' when at least 0.9 "
    "of its kernel time is graph-issued, 'kernel by kernel' when at most 0.1, else 'mixed'. The kernel trace shows when the GPU had "
    "no work, not whether the host was late or the device waited on a dependency: that split needs the HIP "
    "runtime trace (kernel_components.py --host-gaps).")


def gap_class_labels(edges):
    """Labels of the gap size classes for us edges [e1, e2, ...]: '<e1', 'e1-e2', ..., '>=en'."""
    return [f"<{edges[0]:g}"] + [f"{lo:g}-{hi:g}" for lo, hi in zip(edges, edges[1:])] + [f">={edges[-1]:g}"]


def gap_class(us, edges):
    import bisect
    return bisect.bisect_right(edges, us)


def pass_profile(ks, t0, t_next, next_kernel, coll_rx, edges):
    """One pass's PASS_BUSY_RULE reading (times in us): wall, span, busy, idle, idle inside the span and in the tail,
    exchange time, idle per size class, launch mode counts and time, idle by what ends the gap, and the gaps
    [(us, position, previous kernel, next kernel, what ends it, offset from t0)]."""
    ks = sorted(ks)
    ids = Counter(corr(k) for k in ks)
    has_corr = any(c is not None for c in ids)
    seen = set()
    wall = t_next - t0
    coll = 0.0
    busy_iv, coll_iv = [], []
    last_end, last_k = None, None
    gaps = []
    r = dict(wall=wall, graph_n=0, host_n=0, graph_us=0.0, host_us=0.0, segments=0, n=len(ks), seg_starts=[])
    prev_k = None
    for k in ks:
        s, e = k[0], min(k[0] + k[1], t_next)
        c = corr(k)
        if not has_corr:
            how = "unknown"
        elif ids[c] > 1:
            how = "inside graph segment" if c in seen else "graph segment start"
            if c not in seen:
                r["segments"] += 1
                # (the dispatch issued just before it in GPU start order and its queue, this one and its queue, the
                # idle before it): what each segment boundary sits between (--pass-segments)
                r["seg_starts"].append((prev_k[2] if prev_k is not None else "-",
                                        str(prev_k[3]) if prev_k is not None else "-", k[2], str(k[3]),
                                        max(0.0, s - last_end) if last_end is not None else 0.0))
            seen.add(c)
            r["graph_n"] += 1
            r["graph_us"] += k[1]
        else:
            how = "host launch"
            r["host_n"] += 1
            r["host_us"] += k[1]
        if last_end is not None and s > last_end:
            gaps.append((s - last_end, "inside", last_k[2], k[2], how, last_end - t0))
        busy_iv.append((s, e))
        if coll_rx is not None and coll_rx.search(k[2]):
            coll_iv.append((s, e))
        if last_end is None or k[0] + k[1] > last_end:
            last_end, last_k = k[0] + k[1], k
        prev_k = k
    busy = busy_union(busy_iv)
    if coll_iv:
        coll = busy_union(coll_iv)
    span_end = min(last_end, t_next)
    if t_next > last_end:
        gaps.append((t_next - last_end, "tail", last_k[2], next_kernel, "next pass", last_end - t0))
    r.update(span=span_end - t0, busy=busy, idle=max(0.0, wall - busy), tail=max(0.0, t_next - last_end),
             coll=coll, gaps=gaps)
    r["idle_in_span"] = max(0.0, r["idle"] - r["tail"])
    r["cls"] = [0.0] * (len(edges) + 1)
    r["cls_n"] = [0] * (len(edges) + 1)
    r["by_end"] = defaultdict(float)
    for g in gaps:
        r["cls"][gap_class(g[0], edges)] += g[0]
        r["cls_n"][gap_class(g[0], edges)] += 1
        r["by_end"][g[4]] += g[0]
    return r


GAP_ENDS = ("host launch", "graph segment start", "inside graph segment", "next pass", "unknown")


def write_pass_busy(a, per_rank, ranks):
    """--pass-busy: pass_busy.csv (per rank and kind, and 'all ranks'), pass_gaps.csv (idle by gap site: kind, position,
    previous and next kernel, what ends the gap) and pass_top_gaps.csv (the largest single gaps), and the report
    section (PASS_BUSY_RULE)."""
    import heapq
    edges = [float(x) for x in a.gap_classes.split(",") if x.strip()]
    labs = gap_class_labels(edges)
    coll_rx = re.compile(a.pass_collective) if a.pass_collective else None
    acc = defaultdict(lambda: defaultdict(list))   # (rank, kind) -> field -> values (us)
    sites = defaultdict(lambda: [0, 0.0, 0.0])     # (kind, position, prev, next, end) -> n, us, max
    npass = Counter()
    top = defaultdict(list)                        # kind -> heap of (us, ...)
    segs = defaultdict(lambda: [0, 0.0])           # (kind, prev kernel, prev queue, first kernel, queue) -> n, idle us
    utc = a.clock_offset is not None
    for rk in ranks:
        for s in per_rank[rk]:
            t_next = s.get("next_start", s["start_us"] + s["wall_us"])
            r = pass_profile(s["kernels"], s["start_us"], t_next, s.get("next_kernel", "-"), coll_rx, edges)
            kind = s["kind"]
            npass[kind] += 1
            for key in (rk, "all ranks"):
                d = acc[(key, kind)]
                for f in ("wall", "span", "busy", "idle", "idle_in_span", "tail", "coll", "graph_us", "host_us"):
                    d[f].append(r[f])
                for f in ("graph_n", "host_n", "segments", "n"):
                    d[f].append(r[f])
                for i in range(len(labs)):
                    d[f"cls{i}"].append(r["cls"][i])
                    d[f"cls_n{i}"].append(r["cls_n"][i])
                for e in GAP_ENDS:
                    d[f"end:{e}"].append(r["by_end"].get(e, 0.0))
            for pk, pq, fk, fq, idle in r["seg_starts"]:
                x = segs[(kind, pk, pq, fk, fq)]
                x[0] += 1
                x[1] += idle
            for g in r["gaps"]:
                x = sites[(kind, g[1], g[2], g[3], g[4])]
                x[0] += 1
                x[1] += g[0]
                x[2] = max(x[2], g[0])
                item = (g[0], rk, s["step"], utc_iso(s["start_us"] + g[5], a.clock_offset) if utc else "",
                        g[1], g[2], g[3], g[4], s.get("window", ""))
                if len(top[kind]) < a.top:
                    heapq.heappush(top[kind], item)
                else:
                    heapq.heappushpop(top[kind], item)
    mean = lambda v: sum(v) / len(v) if v else 0.0
    keys = [(rk, kind) for kind in sorted({k for _r, k in acc}) for rk in ranks + ["all ranks"] if (rk, kind) in acc]
    fields = (["rank", "kind", "passes", "wall_ms_mean", "wall_ms_p50", "span_ms_mean", "busy_ms_mean", "busy_share",
               "idle_ms_mean", "idle_in_span_ms_mean", "tail_ms_mean", "exchange_ms_mean", "busy_minus_exchange_ms_mean"]
              + [f"idle_ms_{l}" for l in labs] + [f"gaps_{l}" for l in labs]
              + [f"idle_ms_before_{e.replace(' ', '_')}" for e in GAP_ENDS]
              + ["dispatches", "graph_dispatch_share", "graph_time_share", "host_dispatches", "graph_segments",
                 "launch_mode"])
    rows = []
    for rk, kind in keys:
        d = acc[(rk, kind)]
        n = len(d["wall"])
        walls = sorted(d["wall"])
        gn, hn = sum(d["graph_n"]), sum(d["host_n"])
        gs = gn / (gn + hn) if gn + hn else None
        gt = sum(d["graph_us"]) / (sum(d["graph_us"]) + sum(d["host_us"])) if sum(d["graph_us"]) + sum(d["host_us"]) else None
        mode = "-" if gt is None else ("graph replay" if gt >= 0.9 else "kernel by kernel" if gt <= 0.1 else "mixed")
        rows.append([rk, kind, n, mean(d["wall"]) / 1e3, pct(walls, 0.5) / 1e3, mean(d["span"]) / 1e3,
                     mean(d["busy"]) / 1e3, sum(d["busy"]) / sum(d["wall"]) if sum(d["wall"]) else 0.0,
                     mean(d["idle"]) / 1e3, mean(d["idle_in_span"]) / 1e3, mean(d["tail"]) / 1e3,
                     mean(d["coll"]) / 1e3, (mean(d["busy"]) - mean(d["coll"])) / 1e3]
                    + [mean(d[f"cls{i}"]) / 1e3 for i in range(len(labs))]
                    + [mean(d[f"cls_n{i}"]) for i in range(len(labs))]
                    + [mean(d[f"end:{e}"]) / 1e3 for e in GAP_ENDS]
                    + [mean(d["n"]), gs, gt, mean(d["host_n"]), mean(d["segments"]), mode])
    fmt = lambda v: "" if v is None else (f"{v:.4f}" if isinstance(v, float) else str(v))
    with open(os.path.join(a.out, "pass_busy.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(fields)
        for r in rows:
            w.writerow([fmt(v) for v in r])
    srt = sorted(sites.items(), key=lambda x: -x[1][1])
    with open(os.path.join(a.out, "pass_gaps.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kind", "position", "previous_kernel", "next_kernel", "ended_by", "gaps", "gaps_per_pass",
                    "ms_per_pass", "us_mean", "us_max"])
        for (kind, pos, pk, nk, end), (n, us, mx) in srt:
            w.writerow([kind, pos, pk, nk, end, n, f"{n / npass[kind]:.4f}", f"{us / npass[kind] / 1e3:.5f}",
                        f"{us / n:.2f}", f"{mx:.2f}"])
    if a.pass_segments:
        # PASS_SEGMENTS_RULE: every graph segment start of every pass, keyed by the dispatch issued just before it (GPU
        # start order) and its queue, and the segment's first dispatch and its queue; starts per pass and the idle
        # before them (the gap from the latest kernel end to the segment's start, 0 when another queue was busy)
        with open(os.path.join(a.out, "pass_segments.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["kind", "previous_kernel", "previous_queue", "first_kernel", "first_queue", "queue_change",
                        "starts", "starts_per_pass", "idle_ms_per_pass", "idle_us_mean"])
            for (kind, pk, pq, fk, fq), (n, us) in sorted(segs.items(), key=lambda x: (x[0][0], -x[1][0], x[0])):
                w.writerow([kind, pk, pq, fk, fq, int(pk != "-" and pq != fq), n, f"{n / npass[kind]:.4f}",
                            f"{us / npass[kind] / 1e3:.5f}", f"{us / n:.2f}"])
        # --segment-group NAME=REGEX: each start's "PREVIOUS>FIRST" kernel pair goes to the first group whose REGEX
        # searches it, else "other"; starts and idle a pass per kind and group (pass_segment_groups.csv)
        groups = [(g.split("=", 1)[0], re.compile(g.split("=", 1)[1])) for g in (a.segment_group or [])]
        grouped = defaultdict(lambda: [0, 0.0])
        for (kind, pk, pq, fk, fq), (n, us) in segs.items():
            name = next((g for g, rx in groups if rx.search(f"{pk}>{fk}")), "other")
            grouped[(kind, name)][0] += n
            grouped[(kind, name)][1] += us
        order = {g: i for i, (g, _rx) in enumerate(groups + [("other", None)])}
        with open(os.path.join(a.out, "pass_segment_groups.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["kind", "group", "starts", "starts_per_pass", "idle_ms_per_pass"])
            for (kind, name), (n, us) in sorted(grouped.items(), key=lambda x: (x[0][0], order[x[0][1]])):
                w.writerow([kind, name, n, f"{n / npass[kind]:.4f}", f"{us / npass[kind] / 1e3:.5f}"])
    with open(os.path.join(a.out, "pass_top_gaps.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kind", "gap_us", "rank", "step", "window", "start_utc", "position", "previous_kernel",
                    "next_kernel", "ended_by"])
        for kind in sorted(top):
            for g in sorted(top[kind], reverse=True):
                w.writerow([kind, f"{g[0]:.2f}", g[1], g[2], g[8], g[3], g[4], g[5], g[6], g[7]])
    cut = lambda x, n=60: x if len(x) <= n else x[:n - 3] + "..."
    L = ["## Busy time per kind of pass (--pass-busy)", "", PASS_BUSY_RULE, "",
         "Passes per kind (all ranks): " + ", ".join(f"{k} {n}" for k, n in sorted(npass.items())), "",
         "| rank | kind | passes | wall ms mean / p50 | busy ms | busy share | idle ms (in span / tail) | exchange ms "
         "| busy minus exchange ms | idle ms by gap size " + " / ".join(labs) + " | idle ms ended by host launch / "
         "graph segment start / inside segment / next pass | dispatches (graph share, time share) | host dispatches "
         "| graph segments | launch mode |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        i0 = 13
        cls = r[i0:i0 + len(labs)]
        ends = r[i0 + 2 * len(labs):i0 + 2 * len(labs) + 4]
        rest = r[i0 + 2 * len(labs) + len(GAP_ENDS):]
        L.append(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]:.3f} / {r[4]:.3f} | {r[6]:.3f} | {r[7]:.4f} | {r[8]:.3f} "
                 f"({r[9]:.3f} / {r[10]:.3f}) | {r[11]:.3f} | {r[12]:.3f} | " + " / ".join(f"{v:.3f}" for v in cls)
                 + " | " + " / ".join(f"{v:.3f}" for v in ends)
                 + f" | {rest[0]:.1f} ({fmt(rest[1])}, {fmt(rest[2])}) | {rest[3]:.1f} | {rest[4]:.1f} | {rest[5]} |")
    L += ["", f"Idle gap sites, the largest {a.top} per kind by ms per pass (all ranks; pass_gaps.csv lists all):", "",
          "| kind | position | previous kernel | next kernel | ended by | gaps per pass | ms per pass | us mean | us max |",
          "|---|---|---|---|---|---|---|---|---|"]
    for kind in sorted(npass):
        for (k2, pos, pk, nk, end), (n, us, mx) in [x for x in srt if x[0][0] == kind][:a.top]:
            L.append(f"| {kind} | {pos} | `{cut(pk)}` | `{cut(nk)}` | {end} | {n / npass[kind]:.3f} | "
                     f"{us / npass[kind] / 1e3:.4f} | {us / n:.1f} | {mx:.1f} |")
    L += ["", "Largest single gaps per kind (pass_top_gaps.csv):", "",
          "| kind | gap us | rank | step | window | start UTC | position | previous kernel | next kernel | ended by |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for kind in sorted(top):
        for g in sorted(top[kind], reverse=True)[:10]:
            L.append(f"| {kind} | {g[0]:.1f} | {g[1]} | {g[2]} | {g[8]} | {g[3]} | {g[4]} | `{cut(g[5])}` | "
                     f"`{cut(g[6])}` | {g[7]} |")
    return L + [""]


def pct(sorted_vals, q):
    """The q-quantile (0..1) of an ascending list, nearest rank (the lower of two at a tie)."""
    return sorted_vals[min(len(sorted_vals) - 1, max(0, int(q * (len(sorted_vals) - 1))))]


KERNEL_STATS_FIELDS = ["kernel", "ranks", "dispatches", "dispatches_per_rank_step", "total_us", "mean_us", "p10_us",
                       "p50_us", "p90_us", "max_us", "grid_wg_min", "grid_wg_median", "grid_wg_max", "wg_size", "vgpr",
                       "lds_static_bytes", "lds_bytes", "grid_wg_total", "ns_per_wg"]


def stats_keys(ks, context_rx, mark_rx):
    """The --kernel-stats row key of each kernel of one step (ks): its symbol, with --stats-context REGEX the previous
    and next kernels on its hardware queue for a symbol matching REGEX (" | prev=PREV | next=NEXT", "-" when it is
    the queue's first or last in the step), with --stats-step-mark REGEX whether the step holds a kernel matching
    that REGEX."""
    order = sorted(range(len(ks)), key=lambda i: ks[i][0])
    nxt, prv = {}, {}
    last = {}
    for i in order:
        q = str(ks[i][3]) if len(ks[i]) > 3 else "0"
        if q in last:
            nxt[last[q]] = ks[i][2]
            prv[i] = ks[last[q]][2]
        last[q] = i
    suffix = ""
    if mark_rx:
        suffix = " | step=" + ("marked" if any(mark_rx.search(k[2]) for k in ks) else "unmarked")
    keys = []
    for i, k in enumerate(ks):
        key = k[2]
        if context_rx and context_rx.search(k[2]):
            key += " | prev=" + prv.get(i, "-") + " | next=" + nxt.get(i, "-")
        keys.append(key + suffix)
    return keys


def write_kernel_stats(path, kstats, rank_steps, lds=None, mark_steps=None, suffixed=False):
    """--kernel-stats: per kernel symbol over the analysed steps of every rank (rank_steps = their number): dispatches,
    total and per-dispatch duration distribution, and the launch geometry (workgroups min/median/max; workgroup size,
    VGPRs and LDS of the most frequent geometry), sorted by total time; grid_wg_total sums the workgroups of every
    dispatch with a geometry and ns_per_wg is those dispatches' time per workgroup (e.g. ns per query token of a
    kernel launching one workgroup a token). mark_steps ({"marked": n, "unmarked": n}, --stats-step-mark) replaces
    rank_steps by the count of the row's step kind; suffixed (--stats-context or --stats-step-mark): a row's LDS is
    its symbol's, the key before the first " | "."""
    rows = []
    for name, e in kstats.items():
        if mark_steps is not None:
            rank_steps = mark_steps["marked" if name.endswith(" | step=marked") else "unmarked"]
        d = sorted(e["dur"])
        wg = sorted(g[0] for g in e["geo"])
        top = max(set(e["geo"]), key=e["geo"].count) if e["geo"] else ()
        rows.append([name, len(e["ranks"]), len(d), f"{len(d) / max(1, rank_steps):.3f}", f"{sum(d):.1f}",
                     f"{sum(d) / len(d):.2f}", f"{pct(d, 0.1):.2f}", f"{pct(d, 0.5):.2f}", f"{pct(d, 0.9):.2f}",
                     f"{d[-1]:.2f}", wg[0] if wg else "", pct(wg, 0.5) if wg else "", wg[-1] if wg else "",
                     top[1] if top else "", top[2] if top else "", top[5] if top else "",
                     lds_of(name.split(" | ", 1)[0] if suffixed else name, lds),
                     sum(wg) if wg else "", f"{1000 * e['geo_us'] / sum(wg):.2f}" if wg and sum(wg) else ""])
    rows.sort(key=lambda r: -float(r[4]))
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(KERNEL_STATS_FIELDS)
        w.writerows(rows)


def _queue_key(q):
    """Queue IDs in numeric order (9 before 10), any non-numeric ID after them."""
    return (0, int(q), "") if q.isdigit() else (1, 0, q)


STEP_EXCESS_RULE = (
    "--step-excess REGEX (r3-e1, dsv41-mi355-dep8-catch-up-vllm): per rank, the marked steps (holding a kernel whose "
    "name matches REGEX) against the unmarked ones, both limited to a wall under --step-excess-max-ms when given: the "
    "marked steps' count, the unmarked steps' median wall, busy and idle and per-category median, and over the marked "
    "steps the summed excess of each (value less that median); rest = wall excess less idle excess less the "
    "categories' summed excess (negative when kernels of the marked steps ran concurrently). An op a step carries "
    "costs the step its wall excess: e.g. a live rebalance's chunk rounds against the decode-only rounds around them, "
    "split into the transfer (collective_comm), the copies (memcpy_d2d_memset) and the idle GPU (the host).")


def write_step_excess(path, per_rank, ranks, cats, regex, max_ms=None):
    """STEP_EXCESS_RULE: writes step_excess.csv (one row per rank) and returns the report section's lines."""
    rx = re.compile(regex)
    rows = []
    for rk in ranks:
        steps = [x for x in per_rank[rk] if max_ms is None or x["wall_us"] < max_ms * 1e3]
        marked = [x for x in steps if any(rx.search(k[2]) for k in x["kernels"])]
        base = [x for x in steps if not any(rx.search(k[2]) for k in x["kernels"])]
        if not marked or not base:
            rows.append({"rank": rk, "marked": len(marked), "unmarked": len(base)})
            continue
        row = {"rank": rk, "marked": len(marked), "unmarked": len(base)}
        for key in ("wall_us", "busy_us", "idle_us"):
            m = med([x[key] for x in base])
            row["base_" + key] = m
            row["excess_" + key] = sum(x[key] for x in marked) - len(marked) * m
        for c in cats:
            m = med([x["cat"].get(c, 0.0) for x in base])
            row["excess_" + c] = sum(x["cat"].get(c, 0.0) for x in marked) - len(marked) * m
        row["excess_rest_us"] = row["excess_wall_us"] - row["excess_idle_us"] - sum(row["excess_" + c] for c in cats)
        rows.append(row)
    cols = (["rank", "marked", "unmarked", "base_wall_us", "base_busy_us", "base_idle_us", "excess_wall_us",
             "excess_busy_us", "excess_idle_us"] + ["excess_" + c for c in cats] + ["excess_rest_us"])
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([r.get(c, "") if not isinstance(r.get(c), float) else f"{r[c]:.1f}" for c in cols])
    shown = [c for c in cats if any(abs(r.get("excess_" + c, 0.0)) >= 100.0 for r in rows)]
    L = ["", f"## Steps holding `{regex}` against the others (STEP_EXCESS_RULE; ms)", "",
         "| rank | marked steps | others | others' median wall | wall excess | idle excess | "
         + " | ".join(f"{c} excess" for c in shown) + " | rest |", "|---|" + "---|" * (6 + len(shown))]
    for r in rows:
        if "excess_wall_us" not in r:
            L.append(f"| {r['rank']} | {r['marked']} | {r['unmarked']} | - | - | - | " + " | ".join("-" for _ in shown)
                     + " | - |")
            continue
        L.append(f"| {r['rank']} | {r['marked']} | {r['unmarked']} | {r['base_wall_us'] / 1e3:.2f} | "
                 f"{r['excess_wall_us'] / 1e3:.1f} | {r['excess_idle_us'] / 1e3:.1f} | "
                 + " | ".join(f"{r['excess_' + c] / 1e3:.1f}" for c in shown) + f" | {r['excess_rest_us'] / 1e3:.1f} |")
    return L


def write_queue_stats(path, qstats, ranks, cats):
    """queue_stats.csv (rank, queue, category, dispatches, total_us) and the report lines: per rank the queues
    used, and per category the queues its dispatches ran on with their dispatch counts."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rank", "queue", "category", "dispatches", "total_us"])
        for rk in ranks:
            for (q, c), (n, us) in sorted(qstats[rk].items(), key=lambda x: (_queue_key(x[0][0]), cats.index(x[0][1]))):
                w.writerow([rk, q, c, n, f"{us:.1f}"])
    L = ["## Dispatches per hardware queue", "",
         "| rank | queues | category | queues of the category: dispatches |", "|---|---|---|---|"]
    for rk in ranks:
        queues = sorted({q for q, _c in qstats[rk]}, key=_queue_key)
        for c in cats:
            per_q = [(q, qstats[rk][(q, c)][0]) for q in queues if (q, c) in qstats[rk]]
            if per_q:
                L.append(f"| {rk} | {len(queues)} | {c} | {len(per_q)}: "
                         + ", ".join(f"{q}={n}" for q, n in per_q) + " |")
    return L + [""]


def write_symbol_geometry(path, geo, ranks):
    """Per rank and kernel symbol: launches and min/median/max workgroups inside the analysed steps ('in') and
    before the first step ('out', e.g. the phase's prefill)."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rank", "kernel", "in_launches", "in_wg_min", "in_wg_median", "in_wg_max",
                    "out_launches", "out_wg_min", "out_wg_median", "out_wg_max"])
        for rk in ranks:
            for name, d in sorted(geo[rk].items()):
                row = [rk, name]
                for side in ("in", "out"):
                    v = sorted(d[side])
                    row += [len(v), v[0], v[len(v) // 2], v[-1]] if v else [0, "", "", ""]
                w.writerow(row)


def geometry_quantiles(v):
    """p10, p50 and p90 of an ascending list as --geometry-durations and --geometry-bins report them (nearest rank,
    index int(q x n))."""
    return [v[min(len(v) - 1, int(f * len(v)))] for f in (0.1, 0.5, 0.9)]


def write_geometry_durations(path, gdur, ranks, by_size=False, by_context=False):
    """--geometry-durations: per rank, kernel symbol and workgroup count, the launches inside the analysed steps and
    their duration mean / p10 / p50 / p90 (us, nearest-rank percentiles), rows by symbol then workgroups; with
    by_size (--geometry-by-size) also by workgroup size, a workgroup_size column after workgroups; with by_context
    (--geometry-context) also by the context launch's workgroups, a context_workgroups column after those."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rank", "kernel", "workgroups"] + (["workgroup_size"] if by_size else [])
                   + (["context_workgroups"] if by_context else [])
                   + ["launches", "us_mean", "us_p10", "us_p50", "us_p90"])
        for rk in ranks:
            for (name, wg, size, ctx), v in sorted(gdur[rk].items(),
                                                   key=lambda x: (x[0][0], x[0][1], x[0][2] or 0, x[0][3] or 0)):
                v = sorted(v)
                q = geometry_quantiles(v)
                w.writerow([rk, name, wg] + ([size] if by_size else [])
                           + ([ctx if ctx is not None else ""] if by_context else [])
                           + [len(v), f"{sum(v) / len(v):.3f}"] + [f"{x:.3f}" for x in q])


def geometry_rank_ratio(gdur, ranks, steps, min_launches):
    """GEOMETRY_RANK_RATIO_RULE over gdur (rank -> key -> [us]) and steps (rank -> the steps gdur was gathered over):
    (rows, per_rank)
    with rows [(key, median p50, median launches a rank-step, {rank: (launches, p50, ratio)})] for the keys every rank
    launched at least min_launches times, by time share, and per_rank {rank: (weighted mean ratio, excess us a
    rank-step, median ratio over the keys)}."""
    keys = set.intersection(*[set(k for k, v in gdur[rk].items() if len(v) >= min_launches) for rk in ranks]) \
        if ranks else set()
    rows = []
    for k in keys:
        per = {}
        for rk in ranks:
            v = sorted(gdur[rk][k])
            per[rk] = (len(v), geometry_quantiles(v)[1])
        p50s = sorted(p for _, p in per.values())
        med_p50 = statistics.median(p50s)
        med_n = statistics.median(n / max(1, steps[rk]) for rk, (n, _) in per.items())
        rows.append((k, med_p50, med_n, {rk: (n, p, p / med_p50 if med_p50 else float("nan"))
                                         for rk, (n, p) in per.items()}))
    rows.sort(key=lambda r: (-r[1] * r[2], r[0][0], r[0][1], r[0][2] or 0, r[0][3] or 0))
    per_rank = {}
    for rk in ranks:
        wsum = sum(r[1] * r[2] for r in rows)
        wmean = sum(r[1] * r[2] * r[3][rk][2] for r in rows) / wsum if wsum else float("nan")
        excess = sum((r[3][rk][1] - r[1]) * r[3][rk][0] / max(1, steps[rk]) for r in rows)
        med = statistics.median(r[3][rk][2] for r in rows) if rows else float("nan")
        per_rank[rk] = (wmean, excess, med)
    return rows, per_rank


def write_geometry_rank_ratio(path, gdur, ranks, steps, min_launches):
    """--geometry-rank-ratio: geometry_rank_ratio.csv (one row per launch shape and rank: launches, p50 us, ratio to
    the ranks' median p50; then one 'all' row per rank with the weighted mean ratio and, in excess_us_per_step, the
    excess us a rank-step, and one 'median' row per rank with the median of its ratios over the shapes) and the
    report's lines, its shape table the GEOMETRY_RANK_RATIO_TABLE_ROWS largest by time share
    (GEOMETRY_RANK_RATIO_RULE)."""
    rows, per_rank = geometry_rank_ratio(gdur, ranks, steps, min_launches)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kernel", "workgroups", "workgroup_size", "context_workgroups", "median_p50_us",
                    "median_launches_per_step", "rank", "launches", "us_p50", "ratio", "excess_us_per_step"])
        for (name, wg, size, ctx), mp, mn, per in rows:
            for rk in ranks:
                n, p, r = per[rk]
                w.writerow([name, wg, "" if size is None else size, "" if ctx is None else ctx, f"{mp:.3f}",
                            f"{mn:.3f}", rk, n, f"{p:.3f}", f"{r:.4f}", ""])
        for rk in ranks:
            wm, ex, _ = per_rank[rk]
            w.writerow(["all", "", "", "", "", "", rk, "", "", f"{wm:.4f}", f"{ex:.3f}"])
        for rk in ranks:
            w.writerow(["median", "", "", "", "", "", rk, "", "", f"{per_rank[rk][2]:.4f}", ""])
    L = ["", f"## Each rank at equal launch shape (--geometry-rank-ratio {min_launches})", "", GEOMETRY_RANK_RATIO_RULE,
         "", f"{len(rows)} launch shapes on every rank.", "",
         "| rank | weighted mean ratio | median ratio | excess us a rank-step |", "|---|---|---|---|"]
    L += [f"| {rk} | {per_rank[rk][0]:.4f} | {per_rank[rk][2]:.4f} | {per_rank[rk][1]:+.1f} |" for rk in ranks]
    L += ["", f"Ratio per rank, the {min(len(rows), GEOMETRY_RANK_RATIO_TABLE_ROWS)} of {len(rows)} shapes with the "
          "largest time share (every shape is in geometry_rank_ratio.csv):", "",
          "| kernel | workgroups | median p50 us | launches a rank-step | " + " | ".join(ranks) + " |",
          "|---|---|---|---|" + "---|" * len(ranks)]
    for (name, wg, size, ctx), mp, mn, per in rows[:GEOMETRY_RANK_RATIO_TABLE_ROWS]:
        L.append(f"| `{name[:60]}` | {wg} | {mp:.2f} | {mn:.2f} | " + " | ".join(f"{per[rk][2]:.3f}" for rk in ranks)
                 + " |")
    return L


def parse_geometry_bins(spec):
    """--geometry-bins: [(name, lo, hi)] from 'NAME=LO-HI,...' (inclusive workgroup bounds, LO <= HI)."""
    bins = []
    for item in spec.split(","):
        m = re.fullmatch(r"([^=,]+)=(\d+)-(\d+)", item.strip())
        if not m or int(m.group(2)) > int(m.group(3)):
            raise ValueError(f"--geometry-bins: bad bin {item!r} (NAME=LO-HI, LO <= HI)")
        bins.append((m.group(1), int(m.group(2)), int(m.group(3))))
    return bins


def write_geometry_bins(path, gdur, ranks, bins, by_size=False, by_context=False):
    """--geometry-bins: per kernel symbol and bin, the launches of every rank whose workgroup count lies in the bin,
    pooled: launches, workgroups mean, duration mean / p10 / p50 / p90 (us, nearest-rank percentiles); rows by symbol
    then the bins' order; a bin without launches of a symbol is left out. With by_size (--geometry-by-size) per
    symbol and workgroup size, a workgroup_size column after kernel; with by_context (--geometry-context) per context
    workgroups too, a context_workgroups column after those."""
    pooled = defaultdict(lambda: defaultdict(list))  # (symbol, size, context) -> bin -> [(workgroups, us)]
    for rk in ranks:
        for (name, wg, size, ctx), v in gdur[rk].items():
            for b, lo, hi in bins:
                if lo <= wg <= hi:
                    pooled[(name, size, ctx)][b] += [(wg, x) for x in v]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kernel"] + (["workgroup_size"] if by_size else [])
                   + (["context_workgroups"] if by_context else []) + ["bin", "lo", "hi", "launches",
                   "workgroups_mean", "us_mean", "us_p10", "us_p50", "us_p90"])
        for name, size, ctx in sorted(pooled, key=lambda x: (x[0], x[1] or 0, x[2] or 0)):
            for b, lo, hi in bins:
                pts = pooled[(name, size, ctx)].get(b)
                if not pts:
                    continue
                v = sorted(x for _, x in pts)
                q = geometry_quantiles(v)
                w.writerow([name] + ([size] if by_size else [])
                           + ([ctx if ctx is not None else ""] if by_context else []) + [b, lo, hi, len(v),
                           f"{sum(g for g, _ in pts) / len(pts):.1f}", f"{sum(v) / len(v):.3f}"]
                           + [f"{x:.3f}" for x in q])


def utc_iso(t_us, offset_s):
    """A rocprofv3 timestamp (us of the host's boot clock) as UTC ISO 8601 with microseconds, given the host's
    UNIX-time minus boot-clock offset in seconds."""
    import datetime
    t = datetime.datetime.fromtimestamp(t_us / 1e6 + offset_s, tz=datetime.timezone.utc)
    return t.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def select_steps(spec, steps):
    """The analysed steps --detail-steps selects: 'all', 'match:REGEX' (steps holding a kernel whose name matches)
    or comma-separated step indices (as in steps.csv)."""
    if spec == "all":
        return list(steps)
    if spec.startswith("match:"):
        rx = re.compile(spec[len("match:"):])
        return [s for s in steps if any(rx.search(k[2]) for k in s["kernels"])]
    want = {int(x) for x in spec.split(",") if x.strip()}
    return [s for s in steps if s["step"] in want]


def safe_label(rk):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", rk)


def write_detail_steps(a, per_rank, ranks, pats, default, cache, layer_rx):
    """One step_kernels CSV (the --detail columns) per selected step and rank, and detail/index.csv."""
    d = os.path.join(a.out, "detail")
    os.makedirs(d, exist_ok=True)
    n = 0
    with open(os.path.join(d, "index.csv"), "w", newline="") as fi:
        wi = csv.writer(fi)
        wi.writerow(["rank", "step", "file", "wall_us", "busy_us", "n_kernels", "start_utc", "grid_match"])
        grx = re.compile(a.detail_grid) if a.detail_grid else None
        for rk in ranks:
            for st in select_steps(a.detail_steps, per_rank[rk]):
                name = f"step_kernels-{safe_label(rk)}-{st['step']}.csv"
                with open(os.path.join(d, name), "w", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(["rank", "step", "i", "segment", "offset_us", "gap_before_us", "dur_us", "queue",
                                "category", "kernel"] + list(GEOM_FIELDS) + ["lds_bytes"])
                    for i, r in enumerate(kernel_rows(st["kernels"], pats, default, cache, layer_rx)):
                        w.writerow([rk, st["step"], i, r["segment"], f"{r['offset_us']:.2f}", f"{r['gap_us']:.2f}",
                                    f"{r['dur_us']:.2f}", r["queue"], r["cat"], r["name"]]
                                   + ["" if v is None else v for v in (r["geom"] or ("",) * len(GEOM_FIELDS))]
                                   + [lds_of(r["name"], a.lds)])
                wi.writerow([rk, st["step"], name, f"{st['wall_us']:.1f}", f"{st['busy_us']:.1f}", st["n_kernels"],
                             utc_iso(st["start_us"], a.clock_offset) if a.clock_offset is not None else "",
                             max((geom(k)[0] for k in st["kernels"] if grx.search(k[2]) and geom(k)), default="")
                             if grx else ""])
                n += 1
    return ["", f"## Per-step detail: {n} step(s) written to detail/ ({a.detail_steps})"]


def write_detail(a, per_rank, ranks, pats, default, cache, cats, layer_rx):
    L = []
    with open(os.path.join(a.out, "step_kernels.csv"), "w", newline="") as f, \
            open(os.path.join(a.out, "layers.csv"), "w", newline="") as g:
        w, wl = csv.writer(f), csv.writer(g)
        w.writerow(["rank", "step", "i", "segment", "offset_us", "gap_before_us", "dur_us", "queue", "category", "kernel"]
                   + list(GEOM_FIELDS) + ["lds_bytes"])
        wl.writerow(["rank", "step", "segment", "n_kernels", "span_us", "kernel_us", "idle_gap_us"]
                    + [f"{c}_us" for c in cats] + [f"{c}_n" for c in cats])
        for rk in ranks:
            st = per_rank[rk]
            if not st:
                continue
            if a.detail_step is not None:
                pick = st[a.detail_step]
            else:
                walls = sorted(st, key=lambda s: s["wall_us"])
                pick = walls[len(walls) // 2]
            rows = kernel_rows(pick["kernels"], pats, default, cache, layer_rx)
            for i, r in enumerate(rows):
                w.writerow([rk, pick["step"], i, r["segment"], f"{r['offset_us']:.2f}", f"{r['gap_us']:.2f}",
                            f"{r['dur_us']:.2f}", r["queue"], r["cat"], r["name"]]
                           + ["" if v is None else v for v in (r["geom"] or ("",) * len(GEOM_FIELDS))]
                           + [lds_of(r["name"], a.lds)])
            segs = segment_table(rows)
            for sg, d in sorted(segs.items()):
                wl.writerow([rk, pick["step"], sg, d["n"], f"{d['end'] - d['start']:.1f}", f"{d['dur']:.1f}",
                             f"{d['gap']:.1f}"] + [f"{d['cat'].get(c, 0.0):.1f}" for c in cats]
                            + [d["cat_n"].get(c, 0) for c in cats])
            busy = busy_union([(k[0], k[0] + k[1]) for k in pick["kernels"]])
            L += ["", f"## Detail of {rk} step {pick['step']}", "",
                  f"wall {pick['wall_us']:.1f} us, kernels {len(rows)}, kernel-busy (union) {busy:.1f} us, "
                  f"summed idle gaps {sum(r['gap_us'] for r in rows):.1f} us, idle fraction "
                  f"{max(0.0, pick['wall_us'] - busy) / max(1e-9, pick['wall_us']):.3f}; segments {len(segs)}"]
    return L


if __name__ == "__main__":
    main()
