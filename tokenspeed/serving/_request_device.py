"""Private streaming join for batch_log request-work. Indices are local to one launch."""

import itertools
import json
import math
import os
import sqlite3
import tempfile
from collections import Counter
from contextlib import closing, ExitStack
from pathlib import Path


def require(ok, message):
    if not ok:
        raise ValueError(message)


def packed(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False)


def ordered(*times):
    return all(type(x) is int and x > 0 for x in times) and all(x <= y for x, y in zip(times, times[1:]))


def anchor(a):
    lo, wall, raw, hi = a
    require(ordered(lo, hi) and ordered(wall) and ordered(raw), "invalid clock bracket")
    return wall - hi, wall - lo


# These labels must agree with TokenSpeed device_events._selection on the recorded launch.
_FULL_PROMPT = 32768
_DECODE_CAPACITIES = (96, 120)
_TRACE_SHAPES = {"mixed_full", *(f"decode_{n}" for n in _DECODE_CAPACITIES)}


def selection(phase, agreement, decode, query):
    tokens, sizes, extends = agreement
    if phase == "startup":
        return "startup"
    if any(extends):
        return "mixed_full" if sum(sizes) > sum(extends) and _FULL_PROMPT in tokens else "other_prompt"
    if not decode:
        return "eager_decode"
    capacity = decode[1]
    require(max(sizes) <= capacity, "undersized peer graph")
    if query != 6 * capacity or tokens != [6 * n for n in sizes]:
        return "other_width"
    return f"decode_{capacity}" if capacity in _DECODE_CAPACITIES else "other_decode"


def acceptance(a, dispatch, lengths):
    n, p = len(lengths), len(dispatch["prompt"])
    before, after, ended = a["pre_stop"], a["post_stop"], a["ended"]
    outputs = a["prefill_outputs"]
    require(
        a["extends"] == p
        and 0 <= outputs <= p
        and a["decode_width"] == 6
        and len(before) == len(ended) == n
        and after == lengths,
        "post-stop lengths or layout",
    )
    for j, (x, y, stop) in enumerate(zip(before, after, ended)):
        prompt = j < p
        require(
            all(type(v) is int for v in (x, y, stop))
            and stop in (0, 1)
            and (x == y == int(j < outputs) if prompt else 1 <= x <= 6 and 0 <= y <= x and (x == y or stop)),
            "invalid pre-stop width or stop word",
        )


def inputs(s, rows, prompts):
    x = s["inputs"]
    n = len(rows)
    require(sorted(x["order"]) == list(range(n)), "runner permutation")
    actual = [rows[j] for j in x["order"]]
    widths = [r[2] for r in actual]
    drafts = [r[4] for r in actual]
    sizes = [prompts[r[0]] for r in actual]
    batch = s["batch"]
    require(
        batch[:2] == [n, sum(widths)]
        and batch[2] >= n
        and batch[3] >= sum(widths)
        and batch[4] == sum(drafts)
        and x["scheduled"] == widths
        and (x["drafts"] if x["drafts"] is not None else [0] * n) == drafts
        and x["lengths"] == sizes
        and len(set(x["slots"])) == len(x["slots"]) == n
        and min(x["slots"]) >= 0
        and len(x["computed"]) == len(x["prefill"]) == n
        and min(x["computed"]) >= 0
        and all(0 <= k <= p for k, p in zip(x["prefill"], sizes))
        and x["offsets"] == list(itertools.accumulate(widths, initial=0)) + [sum(widths)] * (batch[2] - n)
        and x["logits"] == list(itertools.accumulate((d + 1 for d in drafts), initial=0)),
        "runner slots, lengths, offsets, drafts or padding",
    )
    prefill = [k < p for k, p in zip(x["prefill"], sizes)]
    single = [flag and w - d == 1 and k > 0 for flag, w, d, k in zip(prefill, widths, drafts, x["prefill"])]
    require(
        batch[5] == any(prefill)
        and batch[6] == (single == prefill)
        and (x["as_decode"] == single or (x["as_decode"] is None and not any(single))),
        "prefill-as-decode flags",
    )
    return actual


_SCHEMA = """
pragma journal_mode=off;
pragma temp_store=file;
pragma cache_size=-32768;
create table meta(name text primary key, value text);
create table gap(dp,role,left_seq,right_seq,lo,hi,primary key(dp,role,left_seq)) without rowid;
create table missing(dp,role,left_seq,event,k,primary key(dp,role,event,k)) without rowid;
create table unsupported(dp,i,dispatch,submit,timer,primary key(dp,i)) without rowid;
create table source(dp,role,seq,event,byte,mono,wall,primary key(dp,role,seq)) without rowid;
create table graph(dp,g,seq,kind,descriptor,signature,primary key(dp,g)) without rowid;
create table launch(dp,dispatch,i integer,phase,window,submit,result,lo_ns,hi_ns,pending,timer_pending,
                    live,tokens,chunks,capacity,padded,selection,graphs,host,rows,
                    primary key(dp,dispatch),unique(dp,i)) without rowid;
create table admission(dp,k,rid,phase_index,credit,kind,queue,first_i,first_row,opportunities,
                       upper_ns,primary key(dp,k),unique(phase_index,credit)) without rowid;
create table groups(i integer primary key,window,kind,shape,complete,first_ns,last_ns,dispatch_wall_ns);
create view neighbors as
    select g.*,p.i previous,n.i following,
           coalesce(p.complete and g.complete and n.complete and p.window=g.window and n.window=g.window,0) interior
    from groups g left join groups p on p.i=g.i-1 left join groups n on n.i=g.i+1;
create view members as
    select l.dp,l.i,j.key position,j.value ->> 0 k,j.value ->> 1 inputs,j.value ->> 2 category,
           j.value ->> 3 pre_stop,j.value ->> 4 post_stop,j.value ->> 5 retained,
           j.value ->> 6 ended,j.value ->> 7 flags,j.value ->> 8 schedule_position
    from launch l,json_each(l.rows) j;
create index by_index on launch(i,dp);
create temp table client(id text primary key,record,attempt,used default 0);
create temp table peer(i integer primary key,votes);
create temp table queue(dp,k,entry,release,primary key(dp,k)) without rowid;
create temp table widths(i integer primary key,data);
create temp table calls(rpc integer primary key,method,entry,produced,returned,response,reply,got,output,sent);
create table rpc(dp,rpc,method,entry,produced,returned,response,reply,got,output,sent,primary key(dp,rpc)) without rowid;
create temp table dispatch(d integer primary key,data,timer);
create temp table core(event,k,data,primary key(event,k)) without rowid;
"""


class Reader:
    def __init__(self, owner, db, options, windows):
        self.owner, self.db, self.a, self.windows = owner, db, options, windows
        db.executescript(_SCHEMA)
        self.ts = options.engine == "tokenspeed"
        self.counts = Counter()
        self.summary = dict(
            engine=options.engine,
            revision=options.served_revision,
            windows_ns=windows,
            counts=self.counts,
            streams={},
            qualified={},
            shapes=Counter(),
            rows=Counter(),
        )
        self.low = self.high = None
        self.files = set()
        self.segments = not self.ts and getattr(options, "qualified_device_segments", False)
        self.excluded = set()
        self.holes = []

    def qualify(self, why, n=1):
        if n:
            require(self.a.qualified_device_tail, f"{why}: {n}, need explicit --qualified-device-tail")
            lost = self.summary["qualified"]
            lost[why] = lost.get(why, 0) + n

    def window(self, wall):
        if wall < self.windows[0][1]:
            return "pre_warmup"
        if wall >= self.windows[-1][2]:
            return "drain"
        name = self.owner._observer_window(self.windows, wall)
        return "between" if name == "outside" else name

    def check_anchor(self, a):
        low, high = anchor(a)
        self.low = low if self.low is None else max(low, self.low)
        self.high = high if self.high is None else min(high, self.high)
        # Same tolerance as the native credit reader, after accounting for sample uncertainty.
        require(self.low - self.high <= 1_000_000, "wall clock step or different host")
        return high - low

    def stream(self, role, pid):
        dp = self.dp
        path = self.a.events_dir / "device" / f"{role}-{dp}-{pid}.jsonl"
        require(pid > 0 and pid not in self.files, "reused process identity")
        self.files.add(pid)
        stats = self.summary["streams"][f"{dp}/{role}"] = Counter(pid=pid)
        last = raw = losses = skipped = byte = 0
        self.holes = []
        closed = False
        with path.open("rb") as f:
            for seq, line in enumerate(f, 1):
                try:
                    e = json.loads(line)
                    tag, a = e["event"], e["anchor"]
                    width = self.check_anchor(a)
                    if self.segments and e["seq"] != seq + skipped:
                        n = e["seq"] - seq - skipped
                        require(seq > 1 and n > 0 and not losses and tag != "close", "invalid gap boundary")
                        left = seq + skipped - 1
                        self.holes.append([left, last, a[0], n])
                        self.db.execute("insert into gap values(?,?,?,?,?,?)", (dp, role, left, e["seq"], last, a[0]))
                        skipped += n
                        stats["missing"] += n
                        lost = self.summary["qualified"]
                        lost[role + "_missing"] = lost.get(role + "_missing", 0) + n
                        if role == "worker":
                            e["_break"] = (previous["event"], previous.get("rpc"))
                    seq += skipped
                    previous = e
                    require(
                        all(type(e[k]) is int for k in ("v", "rank", "pid", "seq"))
                        and not closed
                        and line.endswith(b"\n")
                        and (seq == 1) == (tag == "open")
                        and (e["v"], e["pid"], e["rank"], e["seq"]) == (1, pid, dp, seq)
                        and ordered(e["tid"])
                        and (self.ts or e["role"] == role)
                        and a[0] >= last
                        and a[2] >= raw,
                        "identity, sequence, clock or termination",
                    )
                    last, raw = a[3], a[2]
                    stats["max_bracket_ns"] = max(stats["max_bracket_ns"], width)
                    if losses:
                        require(tag in ("result", "close"), "work after close poll")
                    stats[tag] += 1
                    if tag == "result" and e["error"] == "pending_at_close":
                        self.qualify("pending_markers")
                        losses += 1
                    else:
                        require(e.get("error") is None, f"observer error {e.get('error')}")
                    require(type(e["dropped"]) is int and e["dropped"] == losses + skipped, "unexplained drops")
                    self.db.execute("insert into source values(?,?,?,?,?,?,?)", (dp, role, seq, tag, byte, a[0], a[1]))
                    byte += len(line)
                    if tag == "open":
                        require(
                            (e["engine"], e["revision"], e["peers"]) == (self.a.engine, self.a.served_revision, 8),
                            "wrong engine, revision or peers",
                        )
                        if self.ts:
                            require(
                                e["capacity"] is True and e["role"] == "null" and e["dp_rank"] == dp,
                                "capacity mode or aggregate rank",
                            )
                    elif tag == "capture":
                        require(
                            role != "core"
                            and ordered(e["graph"])
                            and isinstance(e["operations"], list)
                            and all(
                                op["name"] and not op.get("error") and "stream" in op and "duration_ms" not in op
                                for op in e["operations"]
                            ),
                            "invalid capture",
                        )
                        self.db.execute(
                            "insert into graph values(?,?,?,?,?,null)",
                            (dp, e["graph"], seq, e.get("kind"), packed(e.get("desc"))),
                        )
                    else:
                        closed = tag == "close"
                        yield e
                except (ValueError, KeyError, TypeError, IndexError, sqlite3.Error) as exc:
                    raise ValueError(f"{path.name}:{seq}: {exc}") from exc
        require(closed, f"{path.name}: missing close")

    def completion(self, s, r):
        before, after = s["before"], s["after"]
        self.check_anchor(before)
        self.check_anchor(after)
        require(ordered(before[3], after[0], after[3], s["anchor"][0], r["anchor"][0]), "submission clocks")
        pending, seen = r["last_pending_ns"], r["observed_ns"]
        failed = r["error"] == "pending_at_close"
        require(r["ranges"] and len(r["ranges"]) <= 1024, "no markers or range overflow")
        streams, graphs = {}, []
        lower = 0
        for row in r["ranges"]:
            x, y = row["record_start_ns"], row["record_end_ns"]
            require(
                row["name"]
                and not row.get("error")
                and len(x) == len(y) == 2
                and ordered(before[3], *x, row["begin_ns"], row["return_ns"], *y, after[0]),
                "invalid marker interval",
            )
            lower = max(lower, y[0])
            if "graph" in row:
                g = row["graph"]
                rec = self.db.execute(
                    "select seq,kind,descriptor,signature from graph where dp=? and g=?", (self.dp, g)
                ).fetchone()
                require(
                    rec
                    and rec[0] < s["seq"]
                    and (
                        self.ts
                        or (row["name"] == "full" and row["desc"] == json.loads(rec[2]))
                        or (row["name"] == "replay" and rec[1] == "breakable")
                    ),
                    "missing or wrong graph generation",
                )
                if self.ts:
                    signature = packed([row.get(k) for k in ("name", "capacity", "query_rows", "variant")])
                    if rec[3] is None:
                        self.db.execute("update graph set signature=? where dp=? and g=?", (signature, self.dp, g))
                    else:
                        require(rec[3] == signature, "graph generation changed shape")
                graphs.append(g)
            elif row["name"] in ("full", "replay", "decode"):
                raise ValueError("missing graph reference")
            if failed:
                require("duration_ms" not in row and "offset_ms" not in row, "pending elapsed range")
                continue
            t, dur, stream = row["offset_ms"], row["duration_ms"], row["stream"]
            require(
                math.isfinite(t)
                and math.isfinite(dur)
                and dur >= 0
                and (t >= streams[stream] if stream in streams else t == 0),
                "invalid stream elapsed time",
            )
            streams[stream] = t
        if pending is not None:
            require(ordered(s["anchor"][3], pending, r["anchor"][0]), "invalid pending poll")
            lower = max(lower, pending)
        require(
            (failed and pending is not None and seen is None)
            or (not failed and ordered(max(s["anchor"][3], lower), seen, r["anchor"][0])),
            "completion bracket",
        )
        self.counts["submissions"] += 1
        self.counts["completed"] += int(not failed)
        self.counts["ranges"] += len(r["ranges"]) if not failed else 0
        return lower, seen, graphs

    def launch(self, s, r, key, i, phase, live, tokens, chunks, cap, padded, label, host, unread=False):
        lo, hi, graphs = self.completion(s, r)
        host["last_pending"] = r["last_pending_ns"]
        window = "startup" if phase == "startup" else self.window(s["before"][1])
        if phase != "startup" and self.window(s["after"][1]) != window:
            window = "crossing"
        self.db.execute(
            "insert into launch values(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                self.dp,
                key,
                i,
                phase,
                window,
                s["seq"],
                r["seq"],
                lo,
                hi,
                int(hi is None),
                int(unread),
                live,
                tokens,
                chunks,
                cap,
                padded,
                label,
                packed(graphs),
                packed(host),
                None,
            ),
        )

    def queue(self, key, fields):
        self.db.execute("insert into admission(dp,k,queue) values(?,?,?)", (self.dp, key, packed(fields)))

    def prompt(self, key, i, j, opportunities, upper):
        require(min(opportunities, upper) >= 0, "prompt precedes registration")
        self.db.execute(
            """update admission set first_i=?,first_row=?,opportunities=?,upper_ns=?
                           where dp=? and k=? and first_i is null""",
            (i, j, opportunities, upper, self.dp, key),
        )

    def t_rank(self, dp, pid, primary, rounds):
        self.dp = dp
        pending, active, counts = {}, set(), Counter()
        self.db.execute("delete from widths")
        self.first = {}
        self.agreement = None
        thread = None
        i = 0
        for e in self.stream("device", pid):
            tag = e["event"]
            if tag != "close":
                thread = thread or e["tid"]
                require(thread == e["tid"], "changed forward thread")
            if tag in ("forward_admit", "forward_release"):
                ids = e["admissions"]
                require(
                    e["after_index"] == i
                    and e["phase"] in ("startup", "serve")
                    and len(set(ids)) == len(ids)
                    and all(ordered(x) for x in ids),
                    "forward queue keys",
                )
                for pos, k in enumerate(ids):
                    record = packed([i, e["seq"], pos, e["anchor"][0], e["phase"]])
                    if tag == "forward_admit":
                        self.db.execute("insert into queue values(?,?,?,null)", (dp, k, record))
                        active.add(k)
                    else:
                        require(k in active, "release without forward admission")
                        active.remove(k)
                        self.db.execute("update queue set release=? where dp=? and k=?", (record, dp, k))
            elif tag == "submit":
                i += 1
                ids = e["admissions"]
                require(
                    e["index"] == i
                    and len(pending) < 8
                    and len(set(ids)) == len(ids) == e["live"]
                    and all(ordered(x) and x in active for x in ids),
                    "launch order or inactive admission",
                )
                f, vectors, phase = primary.execute(
                    """select l.data,r.vectors,r.phase from launch l join rounds r using(i)
                                                       where l.dp=? and l.i=?""",
                    (dp, i),
                ).fetchone()
                f, vectors = json.loads(f), json.loads(vectors)
                entry = e["execute_ns"]
                require(
                    e["phase"] == phase == f["phase"]
                    and e["agreement"] == vectors
                    and len(ids) == f["rows"]
                    and (not ids or ids[0] == f["first_id"])
                    and (entry is None and not ids or ordered(entry, f["mono_ns"]))
                    and ordered(f["mono_ns"], e["before"][0], e["before"][3], f["submitted_ns"], e["after"][0]),
                    "phase, agreement, execution or forward clock",
                )
                label = selection(phase, vectors, f["decode"], e["query_rows"])
                require(label == e["selection"], "selection differs from agreement")
                counts[label] += 1
                pending[i] = e, f
            elif tag == "result":
                j = e["index"]
                s, f = pending.pop(j)
                ids = s["admissions"]
                tokens, _, extends = s["agreement"]
                ranges = e["ranges"]
                decode = [x for x in ranges if x["name"] == "decode"]
                require(
                    len(decode) == int(f["decode"] is not None)
                    and (
                        (not decode and s["query_rows"] is None)
                        or (
                            decode
                            and [decode[0]["variant"], decode[0]["capacity"]] == f["decode"]
                            and decode[0]["query_rows"] == s["query_rows"]
                            and decode[0]["live"] == len(ids)
                        )
                    ),
                    "decode replay or capacity",
                )
                prefill = [x for x in ranges if x["name"] in ("encoder", "decoder", "prefill")]
                for x in prefill:
                    require(
                        ("graph" in x) == (x["capacity"] is not None)
                        and (x["capacity"] is None or x["capacity"] >= x["live_rows"]),
                        "prefill graph",
                    )
                if f["prefill"] or prefill:
                    caps = [x["capacity"] for x in prefill]
                    names = [x["name"] for x in prefill]
                    require(
                        (names == ["encoder", "decoder"] and caps == f["prefill"])
                        or (names == ["prefill"] and caps + [None] == f["prefill"]),
                        "prefill replay capacities",
                    )
                require(
                    ("acceptance" in e) == (bool(ids) and e["error"] is None)
                    and sum(x["name"] == "output_d2h" for x in ranges) == int(bool(ids)),
                    "output staging",
                )
                host = dict(execute=s["execute_ns"], forward=f, before=s["before"], after=s["after"])
                self.launch(
                    s,
                    e,
                    j,
                    j,
                    s["phase"],
                    len(ids),
                    tokens[dp],
                    extends[dp],
                    f["decode"][1] if decode else None,
                    s["query_rows"],
                    s["selection"],
                    host,
                )
                self.db.execute(
                    "insert into widths values(?,?)",
                    (j, packed([ids, e.get("acceptance"), s["execute_ns"] or f["mono_ns"]])),
                )
            elif tag == "close":
                require(
                    not pending and not active and e["dispatched"] == i == rounds and e["counts"] == counts,
                    "forward releases, missing result or dispatch histogram",
                )
            else:
                raise ValueError(f"unknown device event {tag}")

    def t_event(self, e, active):
        tag, i = e["event"], e["index"]
        if tag == "admit":
            k = e["id"]
            entry, release = self.db.execute(
                "select entry,release from queue where dp=? and k=?", (self.dp, k)
            ).fetchone()
            entry, release = json.loads(entry), json.loads(release)
            require(entry[4] == e["phase"] and release[4] == e["phase"], "forward admission phase")
            self.queue(
                k,
                dict(registered=e["mono_ns"], after=i, admit=entry, release=release, pending_abort=e["pending_abort"]),
            )
            self.first[k] = (i, e["mono_ns"])
        elif tag == "agreement":
            self.agreement = e
        elif tag == "dispatch":
            a = self.agreement
            require(
                not e["unresolved"] and a["index"] == i and ordered(a["mono_ns"], e["mono_ns"]),
                "unresolved row or missing agreement",
            )
            (data,) = self.db.execute("select data from widths where i=?", (i,)).fetchone()
            ids, _, entry = json.loads(data)
            require(ordered(e["mono_ns"], entry), "forward execution before control dispatch")
            require(ids == [row[0] for row in e["rows"]], "admissions differ from dispatch order")
            self.db.execute(
                """update launch set host=json_set(host,'$.agreement',json(?),'$.dispatch',?,
                               '$.dispatch_wall',?) where dp=? and i=?""",
                (packed([a["begin_ns"], a["returned_ns"]]), e["mono_ns"], e["wall_ns"], self.dp, i),
            )
            for j, k in enumerate(ids):
                if k in self.first:
                    require(j < len(e["prompt"]) and active[k]["phase"] == e["phase"], "first use is not prompt")
                    after, registered = self.first.pop(k)
                    self.prompt(k, i, j, i - after - 1, a["begin_ns"] - registered)
        elif tag == "finish":
            self.first.pop(e["id"], None)
        elif tag == "close":
            require(
                not self.first
                and not self.db.execute(
                    """select 1 from queue q left join admission a using(dp,k)
                    where q.dp=? and a.k is null limit 1""",
                    (self.dp,),
                ).fetchone(),
                "unmatched forward admission",
            )

    def t_verify(self, dispatch, verify):
        (data,) = self.db.execute("select data from widths where i=?", (dispatch["index"],)).fetchone()
        _, self.widths, _ = json.loads(data)
        if self.widths is not None:
            acceptance(self.widths, dispatch, verify["lengths"])
        self.dispatch = dispatch
        self.verify = verify
        self.rows = []

    def t_row(self, req, j, raw, flags, category, delta):
        pre = end = None
        stats = self.summary["rows"]
        stats[category] += 1
        if self.widths is not None:
            pre, end = self.widths["pre_stop"][j], self.widths["ended"][j]
            stats[category + "_pre"] += pre
            stats[category + "_observed"] += 1
            stats[category + "_device_cut"] += pre - raw
            totals = req["totals"]
            totals[category + "_pre_stop"] += pre
            totals[category + "_device_cut"] += pre - raw
            totals[category + "_observed"] += 1
        else:
            req["totals"]["unknown_pre_stop"] += 1
            stats["unknown_pre_stop"] += 1
        stats[category + "_returned"] += raw
        stats[category + "_committed"] += delta
        self.rows.append([req["id"], self.dispatch["input"][j], category, pre, raw, delta, end, flags, j])

    def t_commit(self, e):
        v = self.verify
        self.db.execute(
            """update launch set rows=?,host=json_set(host,'$.verify',json(?),'$.commit',?)
                           where dp=? and i=?""",
            (packed(self.rows), packed([v["begin_ns"], v["returned_ns"]]), e["mono_ns"], self.dp, e["index"]),
        )

    def v_rank(self, dp, streams, stats, clock):
        self.dp = dp
        db = self.db
        workers = streams[dp, "worker"]
        core = streams[dp, "core"]
        self.qualify("unread_primary_timers", len(stats["pending"]))
        for table in ("dispatch", "calls", "core"):
            db.execute(f"delete from {table}")
        for e in self.owner._observer_events(workers, dp, "worker", Counter()):
            tag = e["phase"]
            if tag == "dispatch":
                db.execute("insert into dispatch values(?,?,null)", (e["seq"], packed(e)))
            elif tag == "timer":
                require(
                    db.execute("update dispatch set timer=? where d=? and timer is null", (packed(e), e["b"])).rowcount,
                    "unmatched primary timer",
                )
            elif tag == "output":
                self.stage("output", e["rpc"], e)
            elif tag == "device":
                self.stage("timer", e["i"], [e["start_ns"], e["end_ns"]])
        self.absent = {}
        self.lost_calls = {}
        self.worker(e, stats, clock)
        self.check_holes()
        self.core(core)
        self.check_holes()
        require(not db.execute("select 1 from core limit 1").fetchone(), "unmatched primary or sidecar key")
        for rpc, method, *fields in db.execute("""select rpc,method,entry,produced,returned,response,reply,got,sent
                from calls where entry is null or produced is null or response is null or returned is null
                or reply is null or (method!='other' and sent is null) or (method='sample_tokens')!=(got is not null)"""):
            absent = {k for k, v in zip(("rpc", "produced", "rpc_return", "response", "reply", "get"), fields)
                      if v is None and (k != "get" or method == "sample_tokens")}
            require(fields[-1] and (method == "sample_tokens" or fields[5] is None)
                    and self.lost_calls.pop(rpc, None) == absent, "unmatched RPC, output, response or reply")
        require(not self.lost_calls, "unexpected RPC evidence in gap")
        db.execute("insert into rpc select ?,* from calls", (dp,))

    def missing(self, role, tag, key, stamp):
        hits = [g for g in self.holes if g[1] <= stamp <= g[2]]
        require(len(hits) == 1 and hits[0][3] > 0, f"missing {tag} outside a unique gap for {key}")
        hits[0][3] -= 1
        self.db.execute("insert into missing values(?,?,?,?,?)", (self.dp, role, hits[0][0], tag, key))

    def check_holes(self):
        require(not any(g[3] for g in self.holes), "unreconciled sequence gap")

    def stage(self, event, k, data):
        self.db.execute("insert into core values(?,?,?)", (event, k, packed(data)))

    def take(self, event, k, stamp=None):
        row = self.db.execute("delete from core where event=? and k=? returning data", (event, k)).fetchone()
        if row is None and self.segments and stamp is not None:
            self.missing("core", event, k, stamp)
            return None
        require(row, f"rank {self.dp}: missing {event} for {k}")
        return json.loads(row[0])

    def v_close(self, e, primary, counts, role):
        reason = "drained" if role == "core" else "shutdown"
        require(
            e["reason"] == reason
            and e["primary_seq"] == primary["seq"] - 1
            and not e["primary_dropped"]
            and e["unread"] == primary["pending"]
            and not e["pending_outputs"]
            and e["interrupted"] is None
            and e["submitted"] == e["results"] == sum(counts.values())
            and e["counts"] == counts
            and e["anchor"][3] <= primary["mono_ns"],
            f"invalid {role} closure",
        )

    def paired_gap(self, e, pending, counts, last_rpc):
        """Only accept response-to-submit gaps bracketed by consecutive live execute/sample pairs."""
        db = self.db
        _, lo, hi, _ = self.holes[-1]
        tag, first = e["_break"]
        right = e["rpc"]
        require(tag == "response" and e["event"] == "submit" and first + 1 == last_rpc
                and e.get("sample_rpc") == right + 1 and right > first and len(pending) == 2
                and e["method"] == "execute_model" and not e["empty"], "unbounded worker gap")
        before, edge = (x[0] for x in pending.values())
        require(edge["rpc"] == first and edge["sample_rpc"] == first + 1
                and before["i"] + 1 == edge["i"] and before["sample_rpc"] < first,
                "unresolved pending set at gap")
        for submit, timer, dispatch, _ in pending.values():
            self.unsupported(dispatch, timer, submit["seq"], lo)
        pending.clear()
        calls = {"rpc", "produced", "rpc_return", "response", "reply"}

        def absent(rpc, tags, stamp):
            require(rpc not in self.lost_calls, "overlapping gap calls")
            self.lost_calls[rpc] = tags
            for name in tags:
                self.missing("worker", name, rpc, stamp)
            if "get" in tags:
                output = self.take("output", rpc)
                require(ordered(lo, output["start_ns"], output["end_ns"], output["mono_ns"], hi),
                        "conversion outside gap")
                db.execute("update calls set output=? where rpc=?", (packed(output), rpc))

        absent(first, {"reply"}, lo)
        absent(first + 1, {"get", "response", "reply"}, lo)
        last = edge["dispatch"]
        index = edge["i"]
        for rpc in range(first + 2, right + 1, 2):
            pair = db.execute("select d,data,timer from dispatch where d>? order by d limit 1", (last,)).fetchone()
            require(pair and pair[2], "missing dispatch in gap")
            d, dispatch, timer = pair[0], json.loads(pair[1]), json.loads(pair[2])
            index += 1
            require(dispatch["rpc"] == rpc and timer["sample_rpc"] == rpc + 1 and timer["i"] == index
                    and ordered(lo, dispatch["mono_ns"], timer["mono_ns"], hi), "unanchored gap dispatch")
            db.executemany("insert into calls(rpc,method) values(?,?)",
                           [(rpc, "execute_model"), (rpc + 1, "sample_tokens")])
            absent(rpc, calls, dispatch["mono_ns"])
            if rpc == right:
                require(d == e["dispatch"] and e["i"] == index, "wrong gap successor")
                absent(rpc + 1, {"rpc"}, timer["mono_ns"])
                self.excluded.add(index)
                return last
            absent(rpc + 1, calls | {"get"}, timer["mono_ns"])
            self.missing("worker", "submit", d, timer["mono_ns"])
            self.unsupported(dispatch, timer, None, timer["mono_ns"])
            db.execute("delete from dispatch where d=?", (d,))
            counts["execute_model"] += 1
            self.absent[rpc] = timer
            last = d
        raise ValueError("unpaired gap")

    def unsupported(self, dispatch, timer, seq, stamp):
        i, d = timer["i"], dispatch["seq"]
        self.missing("worker", "result", d, stamp)
        require(not dispatch["dummy"] and timer.get("sample_rpc") and i is not None, "unsupported gap method")
        self.excluded.add(i)
        self.db.execute("insert into unsupported values(?,?,?,?,?)", (self.dp, i, d, seq, packed(self.take("timer", i))))

    def worker(self, primary, stats, clock):
        db = self.db
        pending, counts = {}, Counter()
        last_rpc = last_dispatch = -1
        nclock = 0
        for e in self.stream("worker", primary["pid"]):
            tag, rpc, now = e["event"], e.get("rpc"), e["anchor"][0]
            if "_break" in e:
                last_dispatch = self.paired_gap(e, pending, counts, last_rpc)
                last_rpc = e["sample_rpc"]
            if tag == "rpc":
                require(
                    type(rpc) is int
                    and rpc > last_rpc
                    and e["reply_rank"] in (0, None)
                    and e["method"] in ("execute_model", "sample_tokens", "execute_dummy_batch", "other"),
                    "worker RPC identity or order",
                )
                db.execute("insert into calls(rpc,method,entry) values(?,?,?)", (rpc, e["method"], now))
                last_rpc = rpc
            elif tag in ("produced", "rpc_return", "response", "reply", "get"):
                column = {"rpc_return": "returned", "get": "got"}.get(tag, tag)
                parent = dict(
                    produced="entry", returned="produced", response="produced", reply="response", got="produced"
                )
                require(
                    (tag != "response" or e["status"] == "SUCCESS")
                    and (tag != "reply" or e["input_exception"] is False)
                    and (tag != "produced" or e["failed"] is False)
                    and ordered(e.get("start_ns", now), now),
                    "RPC failure or bad reply clock",
                )
                require(
                    db.execute(
                        f"""update calls set {column}=? where rpc=? and {column} is null
                                       and ({parent[column]}<=? or ({parent[column]} is null and ?))""",
                        (now, rpc, now, tag == "produced" and self.lost_calls.get(rpc) == {"rpc"}),
                    ).rowcount,
                    "RPC order",
                )
                if tag == "get":
                    output = self.take("output", rpc)
                    require(ordered(now, output["start_ns"], output["end_ns"], output["mono_ns"]), "output wait")
                    db.execute("update calls set output=? where rpc=?", (packed(output), rpc))
            elif tag == "internal_dummy":
                require(ordered(e["start_ns"], now) and e["requested"] >= 0, "internal dummy")
                self.counts["internal_dummy"] += 1
            elif tag == "clock":
                x, y = e["before"], e["after"]
                self.check_anchor(x)
                self.check_anchor(y)
                require(
                    ordered(x[3], y[0], y[3], now)
                    and clock["pid"] == primary["pid"]
                    and abs(clock["wall"] - (x[1] + y[1]) / 2e9) <= 1e-6
                    and abs(clock["sync_us"] * 1000 - (y[3] - x[0])) <= 500,
                    "timer anchor mismatch",
                )
                nclock += 1
                stats["origin_bracket_ns"] = [x[0], y[3]]
            elif tag == "submit":
                d = e["dispatch"]
                require(d > last_dispatch and len(pending) < 8, "dispatch order or overflow")
                pair = db.execute("delete from dispatch where d=? returning data,timer", (d,)).fetchone()
                require(pair, "missing primary dispatch")
                dispatch, timer = json.loads(pair[0]), json.loads(pair[1]) if pair[1] else None
                require(
                    (dispatch["rpc"], dispatch["dummy"]) == (rpc, e["dummy"])
                    and e["empty"] == (not e["dummy"] and not dispatch["tokens"])
                    and (timer is None) == e["empty"]
                    and ordered(dispatch["mono_ns"], e["before"][0]),
                    "dispatch identity",
                )
                require(
                    db.execute(
                        "select 1 from calls where rpc=? and method=? and (entry<=? or (entry is null and ?))",
                        (rpc, e["method"], dispatch["mono_ns"], "_break" in e),
                    ).fetchone(),
                    "wrong execute RPC",
                )
                if timer:
                    require(
                        (timer["i"], timer.get("sample_rpc")) == (e["i"], e.get("sample_rpc"))
                        and ordered(e["before"][3], e["timer_ns"], timer["mono_ns"], e["after"][0]),
                        "timer or sample identity",
                    )
                else:
                    require(e["i"] is None and "sample_rpc" not in e, "empty dispatch timer")
                if not e["dummy"] and not e["empty"]:
                    x, y = e["execute_return"], e["sample_entry"]
                    self.check_anchor(x)
                    self.check_anchor(y)
                    require(
                        ordered(e["before"][3], x[0], x[3], y[0], y[3], e["timer_ns"]) and e["sample_rpc"] == last_rpc,
                        "sample order",
                    )
                if e["method"] == "other":
                    require(e["i"] is None and not e["dummy"], "indexed startup")
                else:
                    require(
                        e["method"] == ("execute_dummy_batch" if e["dummy"] else "execute_model")
                        and (e["i"] is None) == e["empty"],
                        "service dispatch method",
                    )
                    self.stage("submit", rpc, e)
                counts[e["method"]] += 1
                pending[d] = e, timer, dispatch, last_dispatch
                last_dispatch = d
            elif tag == "result":
                s, timer, dispatch, previous = pending.pop(e["dispatch"])
                require(all(e.get(k) == s.get(k) for k in ("rpc", "sample_rpc", "i")), "wrong result key")
                self.v_result(s, e, timer, dispatch, previous, stats)
            elif tag == "close":
                require(
                    nclock == 1 and not pending and not db.execute("select 1 from dispatch limit 1").fetchone(),
                    "missing timer clock, submission or result",
                )
                self.v_close(e, primary, counts, "worker")
            else:
                raise ValueError(f"unknown worker event {tag}")

    def v_result(self, s, r, timer, dispatch, previous, stats):
        i, dp = s["i"], self.dp
        ranges = r["ranges"]
        outer = ranges[0]
        require(outer["name"] == "iteration", "missing iteration range")
        if "gap_ms" in outer or "previous_dispatch" in outer:
            require(
                previous > 0
                and outer["previous_dispatch"] == previous
                and math.isfinite(outer["gap_ms"])
                and outer["gap_ms"] >= 0,
                "wrong predecessor",
            )
        cap = padded = None
        startup = s["method"] == "other"
        phase = "startup" if startup else "empty" if s["empty"] else "dummy" if s["dummy"] else "serve"
        unread = i in stats["pending"]
        host = {
            k: s[k]
            for k in ("before", "execute_return", "sample_entry", "after", "rpc", "sample_rpc", "timer_ns")
            if k in s
        }
        label = phase
        if i is not None:
            if not unread:
                host["timer_wall"] = self.take("timer", i)
            votes = s["votes"]
            descriptors = s["descriptors"]
            require(votes and all(len(v) == 7 and all(len(col) == 8 for col in v) for v in votes), "missing peer votes")
            model, n, tokens, desc, sync = descriptors[0]
            mode, cap, padded = desc[:3]
            require(
                model == "target"
                and mode in ("FULL", "PIECEWISE", "NONE")
                and [mode, n, tokens, cap, padded] == timer["graph"]
                and [tokens, n] == [votes[0][j][dp] for j in (0, 5)]
                and (s["dummy"] or [n, tokens] == [dispatch["requests"], dispatch["tokens"]])
                and sync[1] == max(votes[0][5])
                and sync[0] == (votes[0][0] if sync[3] else [padded] * 8),
                "descriptor, primary graph or local vote",
            )
            label = mode
            full = [x["desc"] for x in ranges if x["name"] == "full"]
            for model, requests, total, selected, agreed in descriptors:
                require(
                    model in ("target", "draft")
                    and requests > 0
                    and total > 0
                    and len(selected) == 6
                    and (selected[0] != "FULL" or selected in full),
                    "missing full replay descriptor",
                )
            require(
                (mode != "FULL" or desc in full)
                and s["batch"][7] == (mode == "FULL")
                and (s["dummy"] or s["batch"][2:4] == [cap or n, padded]),
                "missing full replay or batch shape",
            )
            if not s["dummy"]:
                require(sum(x["name"] == "sample_tokens" for x in ranges) == 1, "missing or repeated sampling")
            agreement = packed([votes, sync, desc if not sync[3] else None])
            if dp == 0:
                self.db.execute("insert into peer values(?,?)", (i, agreement))
            else:
                require(
                    self.db.execute("select 1 from peer where i=? and votes=?", (i, agreement)).fetchone(),
                    "peer vote disagreement",
                )
        self.launch(
            s, r, s["dispatch"], i, phase, dispatch["requests"], dispatch["tokens"], 0, cap, padded, label, host, unread
        )

    def core(self, path):
        pid = int(path.stem.split("-")[-1])
        for e in self.stream("core", pid):
            tag = e["event"]
            if tag in ("enqueue", "dequeue") and "abort" in e:
                self.counts["abort_" + tag] += len(e["abort"])
                self.counts["unkeyed_" + tag] += e["abort"].count(None)
            elif tag in ("arrival", "enqueue", "dequeue", "handle"):
                self.stage(tag, e["receive"], e)
            elif tag in ("add", "plan"):
                self.stage(tag, e["key" if tag == "add" else "b"], e)
            elif tag == "hold":
                require(len(e["rows"]) == 8 and all(len(row) == 7 for row in e["rows"]), "hold peers")
            elif tag == "close":
                close = e
            elif tag != "idle":
                raise ValueError(f"unknown core event {tag}")
        prompts, first, batches = {}, {}, {}
        schedules = 0
        for e in self.owner._observer_events(path, self.dp, "core", Counter()):
            tag, k = e["phase"], e["seq"]
            if tag == "receive":
                self.stage("receive", k, e["mono_ns"])
            elif tag == "add":
                self.v_add(e)
                prompts[k] = e["prompt"]
                first[k] = schedules, e["mono_ns"]
            elif tag == "schedule":
                plan = self.take("plan", k, e["mono_ns"])
                if plan:
                    self.v_plan(plan, e, prompts)
                for key, _, _, prompt, *_ in e["rows"]:
                    if key in first:
                        require(prompt, "first schedule is not prompt")
                        base, registered = first.pop(key)
                        self.stage("first", key, [schedules - base, e["mono_ns"] - registered])
                if e["rows"]:
                    # Resolve prompt lengths now. An abort can retire a key before its result arrives.
                    sizes = {row[0]: prompts[row[0]] for row in e["rows"]}
                    batches[k] = [e, plan and plan["seq"], sizes]
                schedules += 1
            elif tag == "send":
                rpc, method, b = e["rpc"], e["method"], e["b"]
                require(
                    ordered(e["start_ns"], e["end_ns"], e["mono_ns"])
                    and self.db.execute(
                        """update calls set sent=? where rpc=? and method=? and sent is null
                                               and (entry>=? or (entry is null and ?))""",
                        (packed(e), rpc, method, e["start_ns"], "rpc" in self.lost_calls.get(rpc, ())),
                    ).rowcount,
                    "send and RPC mismatch",
                )
                if method == "sample_tokens":
                    require(batches[b][-1]["sample_rpc"] == rpc, "sample schedule mismatch")
                else:
                    s = self.absent.pop(rpc) if rpc in self.absent else self.take("submit", rpc)
                    if b is not None:
                        batches[b].append(s)
                    else:
                        require(s["dummy"] or s["empty"], "unkeyed execution")
            elif tag == "result" and e["b"] is not None:
                schedule, seq, sizes, s = batches.pop(e["b"])
                missing = s["phase"] == "timer" if "phase" in s else False
                actual = schedule["rows"] if missing else inputs(s, schedule["rows"], sizes)
                if seq is None:
                    self.excluded.add(s["i"])
                outputs = {r[0]: r for r in e["rows"]}
                require(
                    e["get_ns"] and ordered(*e["get_ns"], e["update_ns"], e["updated_ns"], e["mono_ns"]),
                    "missing or invalid output wait",
                )
                # The core can enter its wait before conversion and return before the worker logs its reply.
                output = self.db.execute("select output from calls where rpc=?", (s["sample_rpc"],)).fetchone()
                conversion = json.loads(output[0]) if output and output[0] else None
                require(
                    conversion
                    and ordered(s["mono_ns"] if missing else s["after"][3], conversion["start_ns"],
                                conversion["end_ns"], e["get_ns"][1]),
                    "missing or late sample conversion",
                )
                rows = []
                for j, row in enumerate(actual):
                    key, _, n, prompt, drafts, _ = row
                    _, _, verified, raw, after, emitted, reason, _ = outputs[key]
                    require(
                        raw is not None
                        and after is not None
                        and (prompt or verified == drafts == n - 1 == 5)
                        and (emitted is None or emitted == after),
                        "missing sampled work or verification width",
                    )
                    if prompt:
                        rec = self.db.execute(
                            "delete from core where event='first' and k=? returning data", (key,)
                        ).fetchone()
                        if rec:
                            self.prompt(key, s["i"], None if missing else j, *json.loads(rec[0]))
                    if reason:
                        prompts.pop(key, None)
                    if missing:
                        continue
                    category = "prompt" if prompt else "no_handoff" if emitted is None else "handed"
                    rows.append([key, n, category, raw, after, emitted, None, None, s["inputs"]["order"][j]])
                    stats = self.summary["rows"]
                    stats[category] += 1
                    stats[category + "_pre"] += raw
                    stats[category + "_post"] += after
                    stats[category + "_emitted"] += emitted or 0
                for key, _, _, reason in e["extra"]:
                    if reason:
                        prompts.pop(key, None)
                        first.pop(key, None)
                self.db.execute(
                    """update launch set rows=?,chunks=?,host=json_set(host,'$.schedule',?,
                     '$.plan_seq',?,'$.get',json(?),'$.update',json(?),'$.batch',?) where dp=? and i=?""",
                    (
                        packed(rows),
                        sum(r[3] for r in actual),
                        schedule["mono_ns"],
                        seq,
                        packed(e["get_ns"]),
                        packed([e["update_ns"], e["updated_ns"]]),
                        schedule["seq"],
                        self.dp,
                        s["i"],
                    ),
                )
            elif tag == "finish":
                for key, rid in e["rows"]:
                    prompts.pop(key, None)
                    first.pop(key, None)
            elif tag == "close":
                self.v_close(close, e, Counter(), "core")
        require(not batches and not self.absent, "unmatched schedules")

    def v_add(self, e):
        k, rx = e["seq"], e["receive"]
        start = self.take("receive", rx)
        arrival = self.take("arrival", rx, start)
        put = self.take("enqueue", rx, arrival["anchor"][3] if arrival else start)
        get = self.take("dequeue", rx, e["mono_ns"])
        handle = self.take("handle", rx, e["mono_ns"])
        add = self.take("add", k, e["mono_ns"])
        if not all((arrival, put, get, handle, add)):
            require((get is None) == (handle is None) == (add is None)
                    and ((arrival and put) or (not put and get))
                    and len({r["wave"] for r in (arrival, put, get, handle) if r}) == 1
                    and ordered(start, *([arrival["anchor"][0]] if arrival else []),
                                *([put["start_ns"], put["anchor"][0]] if put else []),
                                *([get["anchor"][0], handle["anchor"][0], add["start_ns"]] if get else []),
                                e["mono_ns"], *([add["anchor"][0]] if add else [])), "ambiguous partial queue")
            self.queue(k, dict(receive=start, partial=True, records=[arrival, put, get, handle, add]))
            return
        require(
            put["wave"] == get["wave"] == handle["wave"] == arrival["wave"]
            and ordered(
                start,
                arrival["anchor"][0],
                put["start_ns"],
                get["anchor"][0],
                handle["anchor"][0],
                add["start_ns"],
                e["mono_ns"],
                add["anchor"][0],
            )
            and ordered(put["start_ns"], put["anchor"][0])
            and ordered(get["start_ns"], get["anchor"][0]),
            "queue wave or admission order",
        )
        self.queue(
            k,
            dict(
                receive=start,
                requested=arrival["requested_rank"],
                wave=arrival["wave"],
                enqueue=[put["start_ns"], put["anchor"][0]],
                dequeue=[get["start_ns"], get["anchor"][0]],
                handle=handle["anchor"][0],
                register=[add["start_ns"], e["mono_ns"]],
                depths=add["depths"],
                limit=add["max_tokens"],
                status=add["status"],
            ),
        )

    def v_plan(self, plan, schedule, prompts):
        pools = [[row[0] for row in plan["running"]], *plan["waiting"], plan["deferred"]]
        population = set().union(*pools)
        require(
            len(pools) == len(plan["after"]) == 5
            and [len(p) for p in pools] == plan["depths"]
            and all(k in prompts for p in pools for k in p)
            and all(len(p) == len(set(p)) for p in pools)
            and all(k in population for k, *_ in schedule["rows"])
            and sum(row[2] for row in schedule["rows"]) <= plan["budget"]
            and ordered(schedule["start_ns"], schedule["mono_ns"], plan["anchor"][0]),
            "plan population, budget or schedule order",
        )
        for op, key, *fields in plan["choices"]:
            require(
                op == "threshold" or (op in ("ready", "prefix", "slots", "clip") and key in population),
                "unresolved scheduler choice",
            )

    def native(self, point, path, out):
        db = self.db
        summary = self.summary
        summary["unmatched_exports"] = Counter()
        self.owner._observer_clients(db, point, self.a.credit_db, self.windows[1][2], summary)
        require(not self.counts["attempts_without_request"] and not summary["unmatched_exports"], "missing HTTP origin")
        rt = self.owner._load_request_times_module()
        prefixes = db.execute("select * from credit.worker_prefixes").fetchall()
        self.qualify("client_worker_prefixes", len(prefixes))
        summary["client_prefixes"] = prefixes
        _native_bounds(db, self.windows, summary, "credit")
        with path.open() as f, out.open("x") as dest:
            for line in f:
                req = json.loads(line)
                dp, k = req["dp"], req["id" if self.ts else "key"]
                attempt, client, clocks = self.owner._native_match(db, rt, self.a.engine, req)
                phase = credit = None
                kind = "outside"
                require(not req.get("incomplete") and req.get("bridge") != "ambiguous", "unresolved primary request")
                if attempt:
                    phase, credit = attempt["phase_index"], attempt["credit"]
                    require(
                        not attempt["response_id"] or attempt["response_id"] in (req["rid"], req.get("external")),
                        "response identity mismatch",
                    )
                    require(
                        (not self.ts or req["attempt"] == attempt)
                        and (not req["client"] or client and all(client[key] == v for key, v in req["client"].items())),
                        "different native export or attempt",
                    )
                    total = req["totals"].get("delivered" if self.ts else "emitted", 0)
                    require(clocks["usage"] is None or total == clocks["usage"], "usage differs from service handoff")
                    kind = self.owner._export_group(client, self.windows[1][2]) if client else "unexported"
                    self.counts["linked"] += 1
                    self.counts["cancelled"] += int(bool(attempt["cancelled"]))
                    self.counts["partial"] += int(bool(attempt["partial"]))
                else:
                    stamp = req["admit_ns" if self.ts else "add_ns"]
                    require(
                        not req["client"] and self.owner._observer_window(self.windows, stamp) == "outside",
                        "unidentified in-window service",
                    )
                row = db.execute(
                    """update admission set rid=?,phase_index=?,credit=?,kind=? where dp=? and k=?
                                 and rid is null returning queue,first_i,first_row,opportunities,upper_ns""",
                    (req["rid"], phase, credit, kind, dp, k),
                ).fetchone()
                require(row, "missing or reused admission")
                self.counts["never_selected"] += int(row[1] is None)
                self.counts["request_" + kind] += 1
                req.update(
                    attempt=attempt,
                    observation=clocks,
                    client=client,
                    queue=json.loads(row[0]),
                    first_prompt=row[1:],
                    native_group=kind,
                )
                print(packed(req), file=dest)
        require(
            self.counts["attempts"] == self.counts["linked"]
            and not db.execute("select 1 from admission where rid is null limit 1").fetchone(),
            "unmatched credits or admissions",
        )

    def reduce(self):
        db = self.db
        require(
            not db.execute("select 1 from launch where i is not null and live>0 and rows is null limit 1").fetchone(),
            "unresolved service membership",
        )
        if self.segments:
            self.summary["excluded_indices"] = sorted(self.excluded)
            require(not db.execute("select i from unsupported group by i having count(*)!=8").fetchone(),
                    "asymmetric missing device peers")
        self.summary["offset_bounds_ns"] = [self.low, self.high]
        self.summary["offset_disagreement_ns"] = max(0, self.low - self.high)
        rows = db.execute("""select i,dp,window,live,tokens,chunks,capacity,padded,pending,timer_pending,
                           json_extract(host,'$.before[0]'),json_extract(host,'$.after[3]'),selection,
                           json_extract(host,'$.dispatch_wall'),json_extract(host,'$.before[1]')
                           from launch where i is not null order by i,dp""")
        for i, group in itertools.groupby(rows, lambda x: x[0]):
            group = list(group)
            require([x[1] for x in group] == list(range(8)), "missing rank")
            windows = {r[2] for r in group}
            window = windows.pop() if len(windows) == 1 else "crossing"
            chunks = sum(r[5] for r in group)
            live = sum(r[3] for r in group)
            kind = ("M" if chunks < live else "P") if chunks else "D" if live else "I"
            shape = "other"
            if kind == "M" and any(r[4] == _FULL_PROMPT for r in group):
                shape = "mixed_full"
            if kind == "D":
                for cap in _DECODE_CAPACITIES:
                    if all(
                        r[4] == r[3] * 6
                        and r[6] == cap
                        and r[7] == cap * 6
                        and r[12] == (f"decode_{cap}" if self.ts else "FULL")
                        for r in group
                    ):
                        shape = f"decode_{cap}"
            wall = min(r[13] if self.ts else r[14] for r in group)
            if self.ts and window != "startup" and any(self.window(r[13]) != window for r in group):
                window = "crossing"
            complete = i not in self.excluded and window != "crossing" and not any(r[8] or r[9] for r in group)
            db.execute(
                "insert into groups values(?,?,?,?,?,?,?,?)",
                (i, window, kind, shape, complete, min(r[10] for r in group), max(r[11] for r in group), wall),
            )
            self.summary["shapes"][f"{window}/{kind}/{shape}"] += 1
            self.counts["groups"] += 1
            self.counts["complete_groups"] += int(complete)
            for row in group:
                if row[4] in self.a.device_local_tokens:
                    self.counts[f"local_{row[4]}"] += 1
        self.counts["interior_groups"] = db.execute("select count(*) from neighbors where interior").fetchone()[0]
        self.summary["coverage"] = [
            list(row)
            for row in db.execute("""
            select window,phase,count(*),sum(live),sum(chunks),sum(pending),sum(timer_pending)
            from launch group by window,phase order by window,phase""")
        ]
        self.summary["scope"] = "qualified observations only" if self.summary["qualified"] else "closed streams"
        db.execute("insert into meta values('summary',?)", (packed(self.summary),))


# Earlier launch tables have no affinity on i. Drop the INTEGER affinity on the
# other side too so SQLite can probe by_index without coercing stored keys.
_TRACE_GROUPS = """
        select g.i,g.shape,g.window,g.complete,g.previous,g.following,g.interior,
               count(l.dp),min(l.dp),max(l.dp),sum(l.pending),sum(l.timer_pending),
               max(l.phase='startup'),max(l.window!='sending')
        from neighbors g left join launch l on +g.i=l.i group by g.i order by g.i"""


def trace_candidates(db):
    """Return each observed work key and a set of reasons to exclude its three-group neighborhood."""
    issues, keys = {}, {}
    require(not db.execute("select 1 from groups where typeof(i)!='integer' limit 1").fetchone(),
            "non-integer groups index")
    # vLLM records untimed startup and empty dispatches with no group key.
    require(not db.execute("select 1 from launch where i is not null and typeof(i)!='integer' limit 1").fetchone()
            and not db.execute("""select 1 from launch where i is null
                                   and (phase is null or phase not in ('startup','empty')) limit 1""").fetchone(),
            "non-integer launch index")
    rows = db.execute(_TRACE_GROUPS)
    for i, shape, window, complete, prev, nxt, interior, n, low, high, pending, timer, startup, outside in rows:
        reasons = issues[i] = set()
        if (n, low, high) != (8, 0, 7):
            reasons.add("missing_peer")
        if startup or window == "startup":
            reasons.add("startup")
        if outside or window != "sending":
            reasons.add("outside_sending" if window != "crossing" else "phase_crossing")
        if pending or timer:
            reasons.add("pending")
        if not complete:
            reasons.add("incomplete")
        if shape in _TRACE_SHAPES:
            keys[i] = shape, prev, nxt, interior
    for i, (shape, prev, nxt, interior) in keys.items():
        reasons = issues[i].copy()
        for j in (prev, nxt):
            if j is None:
                reasons.add("missing_adjacent")
            else:
                reasons.update(issues[j])
        if not interior:
            reasons.add("noninterior")
        yield i, shape, reasons


def trace_launch(db, sidecar, role, pid, dp, i):
    """Fetch both native records by the primary join's offsets. The submit thread owns the host calls."""
    launch = dict(db.execute("select * from launch where dp=? and i=?", (dp, i)).fetchone())
    d = launch["dispatch"]
    host = json.loads(launch["host"])
    records = {}
    for tag in ("submit", "result"):
        seq = launch[tag]
        byte, mono, wall = db.execute(
            "select byte,mono,wall from source where dp=? and role=? and seq=? and event=?", (dp, role, seq, tag)
        ).fetchone()
        sidecar.seek(byte)
        e = records[tag] = json.loads(sidecar.readline())
        require(
            (e["event"], e["pid"], e["rank"], e["seq"], e.get("i", e.get("index")), e.get("dispatch", d))
            == (tag, pid, dp, seq, i, d)
            and e["anchor"][:2] == [mono, wall]
            and (role == "device" or e["role"] == role and e["dispatch"] == d),
            "sidecar changed after indexing",
        )
    s, r = records["submit"], records["result"]
    require(
        s["before"] == host["before"] and s["after"] == host["after"]
        and ordered(s["tid"]) and r["observed_ns"] == launch["hi_ns"] and r["error"] is None
        and [m["graph"] for m in r["ranges"] if "graph" in m] == json.loads(launch["graphs"]),
        "inconsistent indexed submission",
    )
    rows = json.loads(launch["rows"] or "[]")
    require(len(rows) == launch["live"] and sum(x[1] for x in rows) == launch["tokens"]
            and sum(x[2] == "prompt" for x in rows) == launch["chunks"]
            and all(x[2] == "prompt" or x[1] == 6 for x in rows), "inconsistent service work")
    launch.update(host=host, rows=rows, pid=pid, tid=s["tid"], graphs=json.loads(launch["graphs"]),
                  ranges=r["ranges"])
    return launch


def ranges(db, events, start, stop):
    """Yield (index, rank, dispatch, result) in [start, stop) from the original unchanged sidecars."""
    summary = json.loads(db.execute("select value from meta where name='summary'").fetchone()[0])
    role = "worker" if summary["engine"] == "vllm" else "device"
    files = {}
    with ExitStack() as stack:
        for i, dp, d, seq, byte in db.execute(
            """select l.i,l.dp,l.dispatch,l.result,s.byte from launch l
                join source s on s.dp=l.dp and s.seq=l.result and s.role=?
                where l.i>=? and l.i<? order by l.i,l.dp""",
            (role, start, stop),
        ):
            pid = summary["streams"][f"{dp}/{role}"]["pid"]
            if dp not in files:
                files[dp] = stack.enter_context((events / "device" / f"{role}-{dp}-{pid}.jsonl").open("rb"))
            files[dp].seek(byte)
            r = json.loads(files[dp].readline())
            require(
                (r["event"], r["pid"], r["rank"], r["seq"], r.get("i", r.get("index")), r.get("dispatch", d))
                == ("result", pid, dp, seq, i, d),
                "sidecar changed after indexing",
            )
            yield i, dp, d, r


def _native_bounds(db, windows, summary, schema):
    bounds = [
        (windows[0][1], None, windows[0][2]),
        (windows[1][1], windows[1][2], windows[-1][2]),
    ]
    for phase, expected in enumerate(bounds):
        marks = dict(
            db.execute(
                f"""select event,data from {schema}.events where phase_index=? and credit is null
                                 and event in ('phase_start','sending_stop','phase_end')""",
                (phase,),
            )
        )
        actual = [
            json.loads(marks[k])[f + "_ns"]
            for k, f in zip(("phase_start", "sending_stop", "phase_end"), ("start", "stop", "end"))
        ]
        require(
            ordered(*actual) and all(y is None or x == y for x, y in zip(actual, expected)),
            "native phase boundaries differ",
        )
        summary[("warmup", "profile")[phase] + "_ns"] = actual


def read_finalized(path):
    """Open a completed device or credit database without creating a journal."""
    return closing(sqlite3.connect(path.resolve(strict=True).as_uri() + "?mode=ro&immutable=1", uri=True))


def credit_windows(point, credits, windows, warm):
    """Return request windows excluding any final AIPerf warmup scrape."""
    with read_finalized(credits) as db:
        ends = db.execute(
            "select data from events where phase_index=0 and credit is null and event='phase_end'"
        ).fetchall()
    require(len(ends) == 1, "need one native warmup end")
    end = json.loads(ends[0][0])["end_ns"]
    name, start, scrape = windows[0]
    if end != scrape:
        with (point / "aiperf/aiperf.log").open() as log:
            require(
                warm.get("schema_version") == "1.1"
                and warm.get("aiperf_version") == "1.0.14"
                and start < end < scrape <= windows[1][1]
                and sum("Server Metrics: Warmup complete, capturing final warmup metrics" in line for line in log) == 1,
                "native phase boundaries differ without a final warmup scrape",
            )
    native = [(name, start, end), *windows[1:]]
    with read_finalized(credits) as db:
        _native_bounds(db, native, {}, "main")
    return native


def join(owner, a, windows):
    owner._check_observer_outputs(a.requests_out, a.device_db)
    files = list((a.events_dir / "device").glob("*.jsonl"))
    require(len(files) == (8 if a.engine == "tokenspeed" else 16), "missing or extra sidecar peers")
    with (
        tempfile.TemporaryDirectory(dir=a.device_db.parent) as scratch,
        tempfile.TemporaryDirectory(dir=a.requests_out.parent) as output,
    ):
        path, database, requests = Path(scratch) / "primary", Path(scratch) / "device", Path(output) / "requests"
        with closing(sqlite3.connect(database, uri=True)) as db:
            reader = Reader(owner, db, a, windows)
            args = a.point, a.events_dir, a.ranks, a.verify_rows, windows, path
            if reader.ts:
                primary = owner.tokenspeed_observer_join(
                    *args, credits=a.credit_db, replay=a.replay_window, forced=a.forced, device=reader
                )
            else:
                primary = owner.vllm_observer_join(*args, device=reader)
            reader.native(a.point, path, requests)
            reader.reduce()
            db.commit()
        os.link(database, a.device_db)
        os.link(requests, a.requests_out)
        return dict(device=reader.summary, primary=primary)


def _transitions(db, dp, records, window):
    active, waiting, selected = set(), set(), set()
    for e in records:
        tag, seq = e["phase"], e["seq"]
        changes = []
        if tag == "add":
            changes.append(("add", seq, e["prompt"], None))
        elif tag == "schedule":
            for k in e["preempted"]:
                changes.append(("preempt", k, None, None))
            for k, retries, replay, cache in e["admitted"]:
                changes.append(("select", k, replay, packed(cache)))
            for k, ctx, n, prompt, *_ in e["rows"]:
                if prompt:
                    changes.append(("later" if k in selected else "first", k, n, ctx))
                    selected.add(k)
        elif tag == "finish":
            changes.extend(("release", k, None, e["reason"]) for k, _ in e["rows"])
        elif tag == "result":
            changes.extend(("release", row[0], None, row[6]) for row in e["rows"] if row[6])
            changes.extend(("release", k, None, reason) for k, _, _, reason in e["extra"] if reason)
        for j, (action, k, n, detail) in enumerate(changes):
            if action == "add":
                require(k not in active | waiting, "duplicate add")
                waiting.add(k)
            elif action == "select":
                waiting.remove(k)
                active.add(k)
            elif action == "preempt":
                active.remove(k)
                waiting.add(k)
            elif action == "release":
                (active if k in active else waiting).remove(k)
                selected.discard(k)
            else:
                require(k in active, "chunk without selection")
            db.execute("insert into transition values(?,?,?,?,?,?,?,?,?,?,?,?)",
                       (dp, seq, j, e["mono_ns"], e["wall_ns"], window(e["wall_ns"]), k, action, n, detail,
                        len(waiting), len(active)))
    require(not active and not waiting and not selected, "unreleased population")


def _abort_rows(dp, e):
    tag = e["event"]
    if tag in ("enqueue", "dequeue") and "abort" in e:
        lo, hi = e["start_ns"], e["anchor"][0]
        require(ordered(lo, hi), "invalid abort interval")
        for j, key in enumerate(e["abort"]):
            yield dp, e["seq"], j, tag, key, lo, hi


def vllm_population(owner, events, db, windows):
    """Index primary transitions and observed plan occupancy. Use with a verified request-work read of the same streams."""
    db.executescript("""
        create table transition(dp,seq,pos,mono,wall,window,k,action,n,detail,waiting,active,
                                primary key(dp,seq,pos)) without rowid;
        create index by_request on transition(dp,k,seq);
        create table plan(dp,b,seq,window,hold,capacity,slots,budget,running,waiting,kv,async_kv,deferred,
                          after_running,after_waiting,allocations,failed,primary key(dp,b)) without rowid;
        create table policy(dp,seq,window,rpc,reason,hold,primary key(dp,seq)) without rowid;
        create table abort_queue(dp,seq,pos,event,k,lo,hi,primary key(dp,seq,pos)) without rowid;
    """)

    def window(wall):
        return owner._observer_window(windows, wall)

    for dp in range(8):
        path, = (events / "device").glob(f"core-{dp}-*.jsonl")
        primary = events / path.name.replace("core-", "events-")
        _transitions(db, dp, owner._observer_events(primary, dp, "core", Counter()), window)
        with path.open("rb") as stream:
            for e in map(json.loads, stream):
                when = window(e["anchor"][1])
                if "abort" in e:
                    db.executemany("insert into abort_queue values(?,?,?,?,?,?,?)", _abort_rows(dp, e))
                elif e["event"] == "plan":
                    allocations = [choice[-1] for choice in e["choices"] if choice[0] == "slots"]
                    db.execute("insert into plan values(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                               (dp, e["b"], e["seq"], when, e["hold"], e["capacity"], e["slots"], e["budget"],
                                *e["depths"], *e["after"][:2], len(allocations), allocations.count(False)))
                elif e["event"] == "hold":
                    db.execute("insert into policy values(?,?,?,?,?,?)",
                               (dp, e["seq"], when, e["rpc"], e["reason"], e["hold"]))
    db.commit()


def _hold_class(source):
    """Load the served CPU policy only, without importing the engine or initializing a device."""
    import hashlib
    from collections.abc import Sequence
    from typing import NamedTuple

    raw = source.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == "3299e042bb251e28fdeb18608577763e5dbec5fcbef2c6841638cab20f322d9d",
            "unsupported dp_prefill_hold.py")
    # The pinned module imports the scheduler. Its pure definitions are contiguous.
    start = raw.index(b"_DEC_TAU_S =")
    end = raw.index(b"class PrefillHold:")
    namespace = dict(math=math, NamedTuple=NamedTuple, Sequence=Sequence)
    exec(compile(raw[start:end], str(source), "exec"), namespace)
    return namespace["PrefillHoldPolicy"]


def _consensus(primary):
    dummy_rpc = None
    for e in primary:
        if e["phase"] == "send" and e["method"] == "execute_dummy_batch":
            dummy_rpc = e["rpc"]
        if e["phase"] == "consensus":
            yield e, dummy_rpc is not None and e["rpc"] == dummy_rpc
            dummy_rpc = None


def _policy_records(owner, db, events, summary, dp, *, limits):
    import orjson

    pid = summary["streams"][f"{dp}/core"]["pid"]
    path = events / "device" / f"core-{dp}-{pid}.jsonl"
    primary = events / f"events-{dp}-{pid}.jsonl"
    syncs = _consensus(owner._observer_events(primary, dp, "core", Counter()))
    previous = 0
    with path.open("rb") as stream:
        for seq, tag, byte, mono in db.execute(
            """select seq,event,byte,mono from source where dp=? and role='core'
               and event in ('open','idle','hold','plan','close') order by seq""", (dp,)
        ):
            stream.seek(byte)
            e = orjson.loads(stream.readline())
            require((e["rank"], e["pid"], e["role"], e["seq"], e["event"], e["anchor"][0]) ==
                    (dp, pid, "core", seq, tag, mono), "wrong core stream or index")
            if tag == "open":
                require(e["revision"] == summary["revision"] and e["peers"] == limits.ranks, "wrong policy recording")
            if tag == "hold":
                pair = next(syncs, None)
                require(pair is not None, "missing primary consensus")
                sync, e["dummy"] = pair
                require(sync["rpc"] == e["rpc"] and type(sync["running"]) is bool
                        and previous < sync["mono_ns"] <= e["start_ns"], "wrong primary consensus")
                e["running"] = sync["running"]
                previous = mono
            yield e
    require(next(syncs, None) is None, "missing hold update")


def _hold_history(records, policy, launches, *, limits):
    import hashlib
    import orjson

    digest = hashlib.sha256()
    reasons, counts, modes = Counter(), Counter(), {}
    resets, idle = [], []
    step, reason = 0, "initial"
    for e in records:
        tag = e["event"]
        if tag == "hold":
            rows = e["rows"]
            require(len(rows) == limits.ranks and all(len(r) == 7 for r in rows), "bad synchronized rows")
            step += 1
            digest.update(orjson.dumps(rows))
            reason = policy.update(rows)
            require((reason, policy.hold) == (e["reason"], e["hold"]) and reason != "invalid",
                    f"policy divergence at update {step}: {reason} vs {e['reason']}")
            reasons[reason] += 1
            counts["dummy_updates"] += e["dummy"]
            # sync_dp_state returns global unfinished work. The recorder sees
            # the update before on_dp_sync applies the reset, even on a dummy.
            if not e["running"]:
                resets.append(step)
                policy.reset()
                reason = "reset"
        elif tag == "idle" and e["idle"] and step:
            idle.append(step)
        elif tag == "plan":
            require(e["hold"] == policy.hold, f"plan disagrees after update {step}")
            counts["plans"] += 1
            if e["seq"] not in launches:
                continue
            i, batch, gate, positive = launches.pop(e["seq"])
            require(batch == e["b"] and gate <= e["anchor"][0] and
                    (e["budget"], e["capacity"]) == (limits.budget, limits.slots), "wrong launch or limits")
            # For single-prompt generation, only unfinished prompt chunks
            # have computed fewer positions than the prompt at plan entry.
            decoding = any(computed >= prompt for _, computed, prompt, *_ in e["running"])
            defer = policy.hold and decoding
            modes[i] = "defer" if defer else "allow"
            counts[reason] += 1
            counts["defer" if defer else "allow"] += 1
            counts["exempt"] += policy.hold and not decoding
            counts["held_positive"] += policy.hold and positive
            counts["deferred_positive"] += defer and positive
            counts["release_zero"] += not policy.hold and not positive
            counts["allow_zero"] += not defer and not positive
    require(not launches, "missing plan records")
    require(idle == resets, f"uncorroborated resets: {idle} vs {resets}")
    return modes, counts, dict(updates=step, reasons=reasons, resets=resets, rows_sha256=digest.hexdigest())


def vllm_permissions(owner, events, database, data, source, *, limits, max_wait, ttft_weight, draft_slots):
    """Validate synchronized policy history and return local modes on an authenticated rank_observations cut."""
    import orjson

    cls = _hold_class(source)
    modes, ranks, history, total = [], [], None, Counter()
    with read_finalized(database) as db:
        summary = json.loads(db.execute("select value from meta where name='summary'").fetchone()[0])
        require(summary["engine"] == "vllm" and data["engine"] == "V" and len(data["ranks"]) == limits.ranks
                and data["windows"] == summary["windows_ns"], "wrong diagnostic")
        for dp, rank in enumerate(data["ranks"]):
            wanted = {i: gate for i, gate, *_ in rank["rounds"]}
            launches, dummy = {}, {}
            for i, phase, host, chunks in db.execute("select i,phase,host,chunks from launch where dp=?", (dp,)):
                if i not in wanted:
                    continue
                h = orjson.loads(host)
                gate = wanted.pop(i)
                require(gate == h.get("schedule"), "schedule mismatch")
                if phase == "dummy":
                    require(gate is None and not chunks, "scheduled dummy")
                    dummy[i] = "dummy"
                else:
                    seq = h["plan_seq"]
                    require(seq is not None and seq not in launches and gate is not None, "missing or repeated plan")
                    launches[seq] = i, h["batch"], gate, bool(chunks)
            require(not wanted, "absent launches in calendar")
            policy = cls(max_wait=max_wait, ttft_weight=ttft_weight, token_budget=limits.budget,
                         input_budget=limits.budget, decode_tokens_per_req=limits.width,
                         draft_slots_per_req=draft_slots, log_stats=False)
            local, counts, checked = _hold_history(
                _policy_records(owner, db, events, summary, dp, limits=limits), policy, launches, limits=limits
            )
            stats = summary["streams"][f"{dp}/core"]
            require(checked["updates"] == stats["hold"] and counts["plans"] == stats["plan"]
                    and (history is None or checked == history), "inconsistent peer history")
            history = checked
            counts["dummy"] = len(dummy)
            ranks.append(counts)
            total.update(counts)
            modes.append(local | dummy)
    return modes, dict(history=history, ranks=ranks, total=total)


def _cache_rank(control, rows):
    """Join one closed reader output to nonempty dispatches, preserving all local plan positions."""
    registered, submitted, claims, plans, counts = {}, {}, {}, [], Counter()
    active = set()
    checked = 0

    def dispatches():
        for e in control:
            if e["event"] == "admit":
                require(e["id"] not in registered, "duplicate registration")
                registered[e["id"]] = e["prompt"]
            elif e["event"] == "dispatch" and not e["idle"]:
                yield e

    stream = dispatches()
    end = None
    for line in rows:
        require(end is None and line.endswith(b"\n"), "cache output termination")
        kind, *fields = line.split()
        if kind == b"c":
            counts[fields[0].decode()] = int(fields[1])
        elif kind == b"s":
            k, length = map(int, fields)
            require(k not in submitted, "repeated cache submission")
            submitted[k] = length
        elif kind == b"a":
            k, equal, estimate, hit, prior, ready, ever, full, one, two, pinned = map(int, fields)
            require(k in submitted and k not in claims and hit == min(one, two), "invalid cache admission")
            claims[k] = dict(equal=equal, estimate=estimate, hit=hit, prior=prior, ready=ready, ever=ever,
                             full=full, one=one, two=two, pinned=pinned, length=submitted[k])
        elif kind == b"p":
            allowed, pending, slots = map(int, fields)
            plans.append([allowed, pending, slots, 0, 0])
        elif kind == b"b":
            n, chunks = map(int, fields)
            e = next(stream)
            require(plans and not plans[-1][3] and n == len(e["rows"]) and chunks == len(e["prompt"])
                    and (not chunks or plans[-1][0]), "batch order, count or permission")
            plans[-1][3:] = [e["index"], chunks]
            for j, row in enumerate(e["rows"]):
                raw = next(rows)
                require(raw.endswith(b"\n") and raw.startswith(b"r ") and row, "missing batch member")
                k, inputs, restart, replay = map(int, raw.split()[1:])
                expected = (e["prefix"][j], e["replay"][j]) if j < chunks else (-1, 0)
                require((k, inputs, restart, replay) == (row[0], e["input"][j], *expected),
                        "cache row differs from dispatch")
                if k not in active:
                    require(j < chunks and claims[k]["hit"] == restart + replay and registered[k] == submitted[k],
                            "first use differs from claim")
                    claims[k].update(first=e["index"], pos=j)
                    active.add(k)
                checked += 1
        elif kind == b"z":
            end, = map(int, fields)
        else:
            raise ValueError("unexpected journal output")
    require(end and counts["close"] == 1 and next(stream, None) is None and checked == counts["row"]
            and registered == submitted and active == claims.keys() == submitted.keys()
            and counts["plan"] == len(plans), "incomplete cache join")
    return dict(sequence=end, counts=counts, plans=plans, claims=claims)


def tokenspeed_cache(owner, events, directory, *, limits):
    """Read private v1 cache reductions for one launch. Require a one-to-one peer plan alignment."""
    ranks = []
    for dp in range(limits.ranks):
        control, = events.glob(f"control-{dp}-*.jsonl")
        pid = int(control.stem.split("-")[-1])
        with (directory / f"{pid}.rows").open("rb") as f:
            ranks.append(_cache_rank(owner._ts_events(control, dp, pid, True), f))
    index = 0
    for peers in zip(*(r["plans"] for r in ranks), strict=True):
        launches = {row[3] for row in peers if row[3]}
        require(len(launches) <= 1, "peer plan alignment")
        if launches:
            i, = launches
            require(i == index+1, "active plan index")
            index = i
    return ranks


def cache_work(cache, links, *, limits):
    """Check all observed prompt inputs and price one-at-a-time prefix substitutions on those same requests."""
    import orjson

    seen = set()
    counts = {}
    for line in links:
        r = orjson.loads(line)
        d, k = r["dp"], r["key"]
        require((d, k) not in seen, "duplicate service link")
        seen.add((d, k))
        row = cache[d]["claims"][k]
        w = r["work"]
        size, hit = row["length"], row["hit"]
        require((size, hit, min(hit, limits.window)) == (w["prompt"], w["cached"], w["replay"]),
                "claim and terminal service disagree")
        phase = "profile" if "profile" in r["labels"] else "warmup" if r["attempt"] else "outside"
        for variant in ("hit", "estimate", "prior", "ready", "ever", "one", "two", "full"):
            h = row[variant]
            replay = min(h, limits.window)
            delta = size - h + replay - w["scheduled"]
            require(variant != "hit" or delta == 0, "scheduled work differs from prediction")
            a = counts.setdefault(phase, {}).setdefault(variant, Counter())
            a.update(n=1, prefix=h, replay=replay, inputs=size-h+replay, more=int(delta>0), less=int(delta<0),
                     excess=max(0, delta), shortfall=max(0, -delta), invalid=int(h>=size))
    require(len(seen) == sum(len(r["claims"]) for r in cache), "incomplete service links")
    return counts
