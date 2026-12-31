"""CPU wire tests for the paired-device mode. No engine imports or profiler execution."""

import gzip
import json
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import kernel_components as kc
import _paired_trace as paired

PARTS = {"tokenspeed": Path(__file__).with_name("parts-ts-dp8ep8.json"),
         "vllm": Path(__file__).with_name("parts-vllm-dep8-ee51a202.json")}
device = kc._load_owner("tokenspeed/serving", "_request_device")

# Only consumed fields of RocPD. Native PID and TID deliberately differ from their SQLite keys.
SCHEMA = """
create table rocpd_info_process(id integer primary key,pid);
create table rocpd_info_thread(id integer primary key,pid,tid);
create table rocpd_info_agent(id integer primary key,type);
create table rocpd_info_kernel_symbol(id integer primary key,kernel_name,display_name);
create table rocpd_string(id integer primary key,string);
create table rocpd_event(id integer primary key,stack_id integer,correlation_id);
create table rocpd_region(id integer primary key,pid,tid,start,end,name_id,event_id);
create table rocpd_hip_event(id integer primary key,pid,tid,start,end,agent_id,queue_id,stream_id,
    hip_event_handle,source_queue_id,name_id,event_id);
create table rocpd_graph_launch(id integer primary key,pid,tid,start,end,agent_id,queue_id,graph_exec_id,
    kernel_dispatch_count,event_id);
create table rocpd_kernel_dispatch(id integer primary key,pid,tid,start,end,agent_id,queue_id,stream_id,
    graph_exec_id,graph_node_id,dispatch_id,kernel_id,grid_size_x,grid_size_y,grid_size_z,
    workgroup_size_x,workgroup_size_y,workgroup_size_z,event_id);
create table rocpd_memory_copy(id integer primary key,pid,tid,start,end,queue_id,stream_id,graph_exec_id,
    graph_node_id,src_agent_id,dst_agent_id,size,name_id,event_id);
insert into rocpd_info_agent values(3,'GPU');
insert into rocpd_info_kernel_symbol values(1,'_hash_ids_kernel',null),(2,'_mhc_init_kernel',null);
insert into rocpd_string values(1,'hipEventRecord'),(2,'hipGraphLaunch'),(3,'hipMemcpyAsync'),
    (4,'HIP_EVENT_RECORD'),(5,'DEVICE_TO_HOST'),(6,'hipStreamWaitEvent'),(7,'HIP_EVENT_WAIT'),(8,'hipLaunchKernel');
"""


def stamp(t):
    return [t, t+500, t-20, t+1]


def traced(db, i, base, eager):
    b = base + 100  # boot time
    for n, fn, t in [(1, 1, 12), (2, 1, 22), (3, 8 if eager else 2, 35), (4, 1, 52), (5, 3, 62),
                     (6, 6, 67), (7, 1, 82), (8, 1, 57), (9, 1, 75)]:
        c = i*10+n
        db.execute("insert into rocpd_event values(?,?,0)", (c, c))
        db.execute("insert into rocpd_region values(?,1,2,?,?,?,?)", (c, b+t, b+t+2, fn, c))
        if fn in (1, 6):
            q = {1: 100, 2: 110, 4: 165, 6: 190, 7: 200, 8: 135, 9: 185}[n]
            db.execute("insert into rocpd_hip_event values(?,1,2,?,?,3,?,?,?,?,?,?)",
                       (c, b+q, b+q+1, 7 if n >= 8 else 4, 20 if n >= 8 else 19, c,
                        7 if n >= 8 else 4 if fn == 1 else 5, 4 if fn == 1 else 7, c))
    c = i*10+3
    if not eager:
        db.execute("insert into rocpd_graph_launch values(?,1,2,?,?,3,4,?,2,?)", (c, b+35, b+37, i+64, c))
    for j, t in enumerate((120, 130), 1):
        db.execute("insert into rocpd_kernel_dispatch values(?,1,2,?,?,3,?,19,?,?,?,?,238592,1,1,256,1,1,?)",
                   (c+j, b+t, b+t+20, 3+j, 0 if eager else i+64, 0 if eager else j, c+j, j, c))
    db.execute("insert into rocpd_memory_copy values(?,1,2,?,?,7,20,0,0,3,1,512,5,?)", (c+2, b+140, b+180, c+2))


def fixture(root, engine="tokenspeed"):
    events, capture, database = root/"events", root/"capture", root/"device.sqlite"
    (events/"device").mkdir(parents=True)
    capture.mkdir()
    for name, t in (("before", 100), ("after", 10000)):
        (capture/f"{name}.json").write_text(json.dumps([t, t+100, t+500, t+1]))
    ts = engine == "tokenspeed"
    role = "device" if ts else "worker"
    with closing(sqlite3.connect(database)) as db:
        batch = kc._load_owner("tokenspeed/serving", "batch_log")
        options = SimpleNamespace(engine=engine, served_revision="a"*40, device_local_tokens=(29822, 29824, 32768))
        reader = device.Reader(batch, db, options, [("sending", 1000, 9000)])
        reader.low, reader.high = 499, 500
        for dp in range(8):
            pid = dp + 100
            reader.summary["streams"][f"{dp}/{role}"] = dict(pid=pid)
            with closing(sqlite3.connect(capture/f"{pid}.db")) as trace, (
                events/"device"/f"{role}-{dp}-{pid}.jsonl").open("wb") as f:
                trace.executescript(SCHEMA)
                trace.execute("insert into rocpd_info_process values(1,?)", (pid,))
                trace.execute("insert into rocpd_info_thread values(2,1,?)", (pid+500,))
                for i, cap in enumerate((80, 96, None, 120, 80), 1):
                    b, d = 1000*i, i if ts else 20+i
                    live = {96: [80,76,78,87,95,83,93,73], 120: [80,64,74,119,93,105,101,62]}.get(cap, [80]*8)[dp]
                    tokens = 6*live if cap else [29822, 29824, 32768, 400, 400, 400, 400, 400][dp]
                    rows = [[k, 6, "verified", 2, 2, 2, 0, 0, k] for k in range(1, live+1 if cap else 3)]
                    if cap is None:
                        rows[0][1:3] = [tokens-6, "prompt"]
                    host = dict(before=stamp(b), after=stamp(b+90), dispatch_wall=b+490)
                    graphs = [i+5] if cap else []
                    ranges = [dict(name=name, stream=901 if name == "copy" else 900,
                                   record_start_ns=[b+x,b+x+6], record_end_ns=[b+y,b+y+6],
                                   begin_ns=b+x+7, return_ns=b+y-1, duration_ms={10: 99, 20: 54, 55: 49}[x]/1e6,
                                   offset_ms=0.000010 if x == 20 else 0)
                              for name, x, y in [(("execution" if ts else "iteration"), 10, 80),
                                                (("decode" if ts else "full") if cap else "eager", 20, 50), ("copy", 55, 73)]]
                    if cap:
                        ranges[1].update(graph=i+5)
                    for tag, seq, t, data in [("submit", i*2, b+92, host),
                                              ("result", i*2+1, b+251, dict(ranges=ranges, error=None, observed_ns=b+250))]:
                        row = dict(pid=pid, rank=dp, role=role, event=tag, seq=seq, anchor=stamp(t), tid=pid+500,
                                   **({"index": i} if ts else {"dispatch": d, "i": i}), **data)
                        db.execute("insert into source values(?,?,?,?,?,?,?)", (dp, role, seq, tag, f.tell(), t, t+500))
                        f.write((json.dumps(row)+"\n").encode())
                    label = f"decode_{cap}" if ts else "FULL"
                    db.execute("insert into launch values(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                               (dp, d, i, "serve", "sending", 2*i, 2*i+1, b+80, b+250, 0, 0, len(rows), tokens,
                                int(not cap), cap, cap*6 if cap else None, label if cap else "mixed_full",
                                json.dumps(graphs), json.dumps(host), json.dumps(rows)))
                    traced(trace, i, b, not cap)
                trace.commit()
        reader.reduce()
        db.commit()
    return database, events, capture, root/"result"


@pytest.mark.parametrize("engine", ["tokenspeed", "vllm"])
def test_triples(tmp_path, engine):
    args = fixture(tmp_path, engine)
    subprocess.run([sys.executable, kc.__file__, "--parts", PARTS[engine], "--paired-device", *args], check=True)
    out = args[-1]
    doc = json.loads((out/"coverage.json").read_text())
    assert doc["parts"] == PARTS[engine].name
    assert doc["kept"] == {"decode_96": 1, "mixed_full": 1, "decode_120": 1}
    assert doc["groups"] == [1, 2, 3, 4, 5]
    with gzip.open(out/"launches.jsonl.gz") as f:
        rows = list(map(json.loads, f))
    assert len(rows) == 40
    assert [r["tokens"] for r in rows[16:19]] == [29822, 29824, 32768]
    assert [r["padded"] for r in rows[8:16]] == [576]*8
    assert [r["padded"] for r in rows[24:32]] == [720]*8
    r = rows[8]
    assert (r["pid"], r["tid"], r["dispatch"]) == (100, 600, 2 if engine == "tokenspeed" else 22)
    assert r["union_ns"] == dict(kernel=30, copy=40, activity=60, overlap=10, uncovered=39)
    assert r["ranges"][1]["attributed_ns"]["kernel"] == 30
    assert r["ranges"][0]["stream_ns"]["uncovered"] == 69
    assert r["ranges"][1]["stream_ns"]["uncovered"] == 24
    assert r["ranges"][2]["stream_ns"]["uncovered"] == 9
    assert r["observed_ns"]["activity"] == 60
    assert r["calls"][2]["generation"] == 7
    assert rows[16]["calls"][2]["children"][0]["grid_x"] // 8 == 29824
    assert rows[16]["tokens"] == 29822
    assert r["calls"][2]["children"][1]["part"] and r["calls"][2]["children"][2]["node"] == 2
    assert {tuple(x[:2]) for x in r["lanes"]} == {(19, 4), (19, 5), (20, 7)}
    assert r["calls"][6]["children"][0]["source_queue"] == 5


@pytest.mark.parametrize("change,reason", [
    ("update rocpd_graph_launch set queue_id=9 where id=23", "graph_queue"),
    ("update rocpd_hip_event set name_id=7 where id=21", "marker_operation"),
    ("update rocpd_hip_event set hip_event_handle=21 where id=22", "marker_reused"),
    ("update rocpd_memory_copy set event_id=null where id=25", "orphan_activity"),
    ("update rocpd_graph_launch set kernel_dispatch_count=3 where id=23", "graph_count"),
    ("update rocpd_kernel_dispatch set graph_exec_id=44 where id=24", "graph_identity"),
    ("update rocpd_kernel_dispatch set tid=9 where id=24", "activity_thread"),
    ("update rocpd_kernel_dispatch set dispatch_id=25 where id=24", "duplicate_dispatch"),
    ("update rocpd_event set stack_id=23 where id=25", "ambiguous_api"),
    ("update rocpd_kernel_dispatch set stream_id=900 where id=24", "stream_or_interval"),
    ("update rocpd_region set start=start-3 where id=21", "marker_clock"),
    ("delete from rocpd_hip_event where id=21", "marker_event"),
    ("delete from rocpd_region where id between 21 and 29", "unmatched_launch"),
    ("update rocpd_memory_copy set end=end+100 where id=25", "activity_clock"),
])
def test_bad_child(tmp_path, change, reason):
    args = fixture(tmp_path)
    with closing(sqlite3.connect(args[2]/"100.db")) as db:
        db.execute(change)
        db.commit()
    paired.run(kc, args, PARTS["tokenspeed"])
    doc = json.loads((args[-1]/"coverage.json").read_text())
    assert doc["rejected_launches"] == {reason: 1}
    assert doc["rejected_centers"] == {reason: 2}
    assert doc["kept"] == {"decode_120": 1}
    assert doc["groups"] == [3, 4, 5]


@pytest.mark.parametrize("change,reason", [
    ("delete from launch where dp=4 and i=2", "missing_peer"),
    ("delete from groups where i=1", "missing_adjacent"),
    ("update launch set pending=1 where dp=0 and i=1", "pending"),
    ("update launch set timer_pending=1 where dp=2 and i=1", "pending"),
    ("update groups set window='crossing' where i=1", "phase_crossing"),
    ("update launch set phase='startup' where dp=0 and i=1", "startup"),
])
def test_work_refusals(tmp_path, change, reason):
    db, *_ = fixture(tmp_path)
    with closing(sqlite3.connect(db)) as con:
        con.execute(change)
        assert reason in next(device.trace_candidates(con))[2]


def test_clocks_and_missing_pid(tmp_path):
    args = fixture(tmp_path)
    (args[2]/"100.db").rename(tmp_path/"unrelated.db")
    paired.run(kc, args, PARTS["tokenspeed"])
    doc = json.loads((args[-1]/"coverage.json").read_text())
    assert doc["kept"] == {} and doc["rejected_launches"] == {"missing_trace_peer": 5}
    (args[2]/"after.json").write_text("[10000,10200,10500,10001]")
    with pytest.raises(ValueError, match="clock brackets"):
        paired.run(kc, [*args[:3], tmp_path/"again"], PARTS["tokenspeed"])


def test_foreign_thread_overlap_is_not_launch_work(tmp_path):
    args = fixture(tmp_path)
    with closing(sqlite3.connect(args[2]/"100.db")) as db:
        db.executescript("""
            insert into rocpd_info_thread values(9,1,777);
            insert into rocpd_event values(99,99,0);
            insert into rocpd_region values(99,1,9,2135,2137,8,99);
            insert into rocpd_kernel_dispatch values(99,1,9,2191,2211,3,8,21,0,0,99,1,238592,1,1,256,1,1,99);
        """)
    paired.run(kc, args, PARTS["tokenspeed"])
    with gzip.open(args[-1]/"launches.jsonl.gz") as f:
        r = list(map(json.loads, f))[8]
    assert r["other_thread_children"] == 1
    assert r["union_ns"]["activity"] == 60 and r["observed_ns"]["activity"] == 70


def test_ambiguous_host_and_completion_boundary(tmp_path):
    args = fixture(tmp_path)
    with closing(sqlite3.connect(args[0])) as db:
        db.execute("update launch set host=json_set(host,'$.after[0]',2020) where dp=0 and i=1")
        db.execute("update meta set value=json_set(value,'$.windows_ns[0][2]',5750)")
        db.commit()
    paired.run(kc, args, PARTS["tokenspeed"])
    doc = json.loads((args[-1]/"coverage.json").read_text())
    assert doc["rejected_launches"] == {"overlapping_submissions": 2, "phase_crossing": 8}
    assert doc["kept"] == {}


def test_duplicate_process(tmp_path):
    args = fixture(tmp_path)
    with closing(sqlite3.connect(args[2]/"107.db")) as db:
        db.execute("update rocpd_info_process set pid=100")
        db.commit()
    with pytest.raises(ValueError, match="duplicate profiler PID"):
        paired.run(kc, args, PARTS["tokenspeed"])


def test_paired_needs_parts():
    result = subprocess.run([sys.executable, kc.__file__, "--paired-device", "db", "events", "trace", "out"],
                            capture_output=True, text=True)
    assert result.returncode == 2 and "--paired-device requires --parts" in result.stderr


def test_legacy_fields():
    import csv
    legacy = Path(kc.ANALYZE_TRACE.__file__).parent/"fixtures/lds/r9-c-trace-ts-dep8-c1024_kernel_trace.csv"
    with legacy.open() as f:
        fields = set(next(csv.reader(f)))
    assert {"Queue_Id", "Stream_Id", "Thread_Id", "Dispatch_Id", "Correlation_Id"} <= fields
    assert fields.isdisjoint({"Process_Id", "Graph_Exec_Id", "Graph_Node_Id"})


def test_disagreeing_wall_brackets(tmp_path):
    args = fixture(tmp_path)
    (args[2]/"after.json").write_text("[10000,10100,10502,10001]")
    with pytest.raises(ValueError, match="Unix/monotonic"):
        paired.run(kc, args, PARTS["tokenspeed"])


def test_wrong_width_cannot_keep_the_shape(tmp_path):
    args = fixture(tmp_path)
    with closing(sqlite3.connect(args[0])) as db:
        db.execute("update launch set rows=json_set(rows,'$[0][1]',5,'$[1][1]',7) where dp=0 and i=2")
        db.commit()
    with pytest.raises(ValueError, match="inconsistent service work"):
        paired.run(kc, args, PARTS["tokenspeed"])


@pytest.mark.parametrize("legacy", [True, False])
def test_indexed_peers(tmp_path, monkeypatch, legacy):
    if legacy:
        monkeypatch.setattr(device, "_SCHEMA", device._SCHEMA.replace("dispatch,i integer,phase", "dispatch,i,phase"))
    database, *_ = fixture(tmp_path)
    with closing(sqlite3.connect(database)) as db:
        assert db.execute("select type from pragma_table_info('launch') where name='i'").fetchone()[0] == (
            "" if legacy else "INTEGER")
        plan = [r[-1] for r in db.execute("explain query plan " + device._TRACE_GROUPS)]
        assert any("SEARCH l USING INDEX by_index (i=?)" in row for row in plan), plan
        db.execute("update launch set timer_pending=1 where dp=1 and i=1")
        db.execute("delete from launch where dp=6 and i=5")
        old = device._TRACE_GROUPS.replace("+g.i=l.i", "g.i=l.i")
        assert list(db.execute(device._TRACE_GROUPS)) == list(db.execute(old))
        assert list(device.trace_candidates(db)) == [
            (2, "decode_96", {"pending"}), (3, "mixed_full", set()), (4, "decode_120", {"missing_peer"})]
        for value in (None, 1.5, b"3", "3" if legacy else "3a"):
            db.execute("update launch set i=? where dp=0 and dispatch=3", (value,))
            with pytest.raises(ValueError, match="non-integer launch index"):
                list(device.trace_candidates(db))


def ledger(args, engine="tokenspeed"):
    paired.run(kc, args, PARTS[engine])
    out = args[-1]
    doc = json.loads((out/"coverage.json").read_text())
    with gzip.open(out/"links.jsonl.gz") as f:
        row = next(r for r in map(json.loads, f) if r["dp"] == 0 and r["i"] == 2)
    with gzip.open(out/"unlinked.jsonl.gz") as f:
        residual = list(map(json.loads, f))
    return doc, row, residual


@pytest.mark.parametrize("engine", ["tokenspeed", "vllm"])
def test_api_links_survive_bad_marker_order(tmp_path, engine):
    args = fixture(tmp_path, engine)
    with closing(sqlite3.connect(args[2]/"100.db")) as db:
        db.executescript("""
            update rocpd_hip_event set start=2113 where id=21;
            update rocpd_hip_event set start=2183 where id=27;
            update rocpd_graph_launch set queue_id=0 where id=23;
            update rocpd_kernel_dispatch set graph_node_id=graph_node_id-1 where event_id=23;
            update rocpd_memory_copy set queue_id=null where id=25;
            insert into rocpd_event values(111,111,0),(112,112,0);
            insert into rocpd_region values(111,1,2,2105,2108,8,111),(112,1,2,2160,2161,3,112);
            insert into rocpd_kernel_dispatch values
                (111,1,2,2191,2198,3,4,0,0,0,111,1,256,1,1,256,1,1,111),
                (112,1,2,2241,2250,3,7,20,0,0,112,1,256,1,1,256,1,1,112);
        """)
    doc, row, residual = ledger(args, engine)
    assert not residual and doc["rejected_launches"] == {"marker_order": 1}
    assert doc["kept"] == {"decode_120": 1}
    assert doc["linked_centers"] == [[2, "decode_96"], [3, "mixed_full"], [4, "decode_120"]]
    assert row["counts"]["unmarked"] == row["counts"]["memcpy_kernels"] == 1
    assert row["counts"]["copy_without_queue"] == row["counts"]["inverted_pairs"] == 1
    assert row["counts"]["start_in_api"] == 2 and row["counts"]["zero_summary_queue"] == 1
    assert row["counts"]["graph_nodes_zero"] == 1 and row["counts"]["copy_bytes"] == 512
    assert row["raw_union_ns"] == dict(kernel=37, copy=40, overlap=10, activity=67)
    assert "device_ns" not in row and all("device_ns" not in m for m in row["ranges"])
    replay = next(a for a in row["calls"] if a["corr"] == 23)
    assert replay["host_generation"] == 7
    assert [r["queue"] for r in replay["children"]] == [0, 4, 5]


@pytest.mark.parametrize("change,reason", [
    ("update rocpd_kernel_dispatch set graph_node_id=null where id=24", "graph_identity"),
    ("update rocpd_kernel_dispatch set graph_node_id=-1 where id=24", "graph_identity"),
    ("update rocpd_kernel_dispatch set graph_node_id=2 where id=24", "duplicate_node"),
    ("update rocpd_graph_launch set graph_exec_id=0 where id=23", "graph_identity"),
    ("update rocpd_graph_launch set kernel_dispatch_count=1 where id=23", "graph_count"),
    ("update rocpd_kernel_dispatch set dispatch_id=24 where id=25", "duplicate_dispatch"),
])
def test_bad_graph_has_no_verified_children(tmp_path, change, reason):
    args = fixture(tmp_path)
    with closing(sqlite3.connect(args[2]/"100.db")) as db:
        db.executescript(change)
    doc, row, residual = ledger(args)
    assert doc["rejected_launches"] == {reason: 1}
    assert doc["linked_centers"] == [[4, "decode_120"]]
    assert [(r["id"], r["reason"]) for r in residual] == [(24, reason), (25, reason)]
    assert row["issues"][reason] == 1 and row["raw_union_ns"]["activity"] == 40


def test_zero_node_and_unproven_queue(tmp_path):
    args = fixture(tmp_path)
    with closing(sqlite3.connect(args[2]/"100.db")) as db:
        db.executescript("""
            update rocpd_kernel_dispatch set graph_node_id=0 where id=24;
            update rocpd_graph_launch set queue_id=0 where id=43;
            update rocpd_hip_event set start=3113 where id=31;
        """)
    doc, row, residual = ledger(args)
    assert not residual and row["counts"]["graph_nodes_zero"] == 1
    assert doc["rejected_launches"] == {"graph_queue": 1, "marker_enqueue": 1}
    assert len(doc["linked_centers"]) == 3


def test_missing_copy_and_external_activity(tmp_path):
    args = fixture(tmp_path)
    with closing(sqlite3.connect(args[2]/"100.db")) as db:
        db.executescript("""
            update rocpd_memory_copy set event_id=null where id=25;
            insert into rocpd_info_thread values(9,1,777);
            insert into rocpd_event values(99,99,0);
            insert into rocpd_region values(99,1,9,2135,2137,8,99);
            insert into rocpd_kernel_dispatch values(99,1,9,2210,2225,3,8,21,0,0,99,1,256,1,1,256,1,1,99);
        """)
    doc, row, residual = ledger(args)
    assert row["issues"] == {"memcpy_without_activity": 1}
    assert {r["reason"] for r in residual} == {"other_thread", "orphan_activity"}
    assert doc["trace"]["0"]["raw_union_ns"]["intersection_unlinked"] == 15


def test_earlier_enqueue_cannot_hide_an_inverted_pair(tmp_path):
    args = fixture(tmp_path)
    with closing(sqlite3.connect(args[2]/"100.db")) as db:
        db.executescript("""
            update rocpd_hip_event set start=2113 where id=21;
            update rocpd_hip_event set start=2153 where id=24;
        """)
    doc, row, residual = ledger(args)
    assert not residual and doc["rejected_launches"] == {"marker_order": 1}
    assert row["marker_offset_ns"] == [98, 102]
    assert doc["trace"]["0"]["marker_offset_ns"] == row["marker_offset_ns"]
    assert doc["linked_groups"] == [1, 2, 3, 4, 5]
    assert doc["linked_counts"]["kernel"] == 80 and doc["linked_counts"]["copy"] == 40


@pytest.mark.parametrize("segments,second,issue", [
    (2, 77, None), (3, 77, "missing_replay"), (1, 77, "repeated_replay"), (2, 66, "repeated_replay"),
])
def test_breakable_host_links(tmp_path, segments, second, issue):
    args = fixture(tmp_path, "vllm")
    path = args[1]/"device"/"worker-0-100.jsonl"
    records = list(map(json.loads, path.read_bytes().splitlines()))
    records.insert(0, dict(event="capture", role="worker", pid=100, rank=0, seq=1, anchor=stamp(101),
                           graph=7, kind="breakable", segments=segments, breaks=segments-1))
    with closing(sqlite3.connect(args[0])) as db, path.open("wb") as f:
        db.execute("insert into source values(0,'worker',1,'capture',0,101,601)")
        db.execute("insert into graph values(0,7,1,'breakable','null',null)")
        for r in records:
            if r["seq"] == 5:
                r["ranges"][1]["name"] = "replay"
            db.execute("update source set byte=? where dp=0 and seq=?", (f.tell(), r["seq"]))
            f.write((json.dumps(r)+"\n").encode())
        db.commit()
    with closing(sqlite3.connect(args[2]/"100.db")) as db:
        db.executescript(f"""
            update rocpd_graph_launch set kernel_dispatch_count=1 where id=23;
            insert into rocpd_event values(60,60,0);
            insert into rocpd_region values(60,1,2,2140,2142,2,60);
            insert into rocpd_graph_launch values(60,1,2,2140,2142,3,4,{second},1,60);
            update rocpd_kernel_dispatch set event_id=60,graph_exec_id={second} where id=25;
        """)
    doc, row, residual = ledger(args, "vllm")
    assert not residual and row["issues"] == ({issue: 1} if issue else {})
    assert doc["linked_shapes"].get("decode_96", 0) == int(not issue)
    assert doc["rejected_launches"] == {"repeated_replay": 1}
    if not issue:
        assert [a["host_generation"] for a in row["calls"] if a["fn"] == "hipGraphLaunch"] == [7, 7]
