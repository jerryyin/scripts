"""Small DP8 wire fixtures for batch_log request-work. No engine or accelerator imports."""

import json
import sqlite3
from contextlib import closing

import pytest

from test_batch_log import _ts_fixture
from test_vllm_steps import _observer_point, _write_observer_streams
import batch_log
import _request_device as reader


REV = "a" * 40
NS = 10**9


def stamp(t):
    return [t, t, t, t]


def marker(name, t, **fields):
    return dict(
        name=name,
        stream=1,
        record_start_ns=[t, t],
        record_end_ns=[t, t],
        begin_ns=t,
        return_ns=t,
        duration_ms=1.0,
        offset_ms=0.0,
        **fields,
    )


def sidecar(streams, path, engine, rank, pid, role):
    rows = streams[path / f"{role}-{rank}-{pid}.jsonl"] = []

    def emit(tag, t, **data):
        rows.append(
            dict(v=1, event=tag, rank=rank, pid=pid, seq=len(rows) + 1, tid=pid, dropped=0, anchor=stamp(t), **data)
        )
        if engine == "vllm":
            rows[-1]["role"] = role

    extra = {} if engine == "vllm" else dict(role="null", dp_rank=rank, capacity=True)
    emit("open", 1, revision=REV, engine=engine, peers=8, **extra)
    return emit


def credits(point, warm, requests):
    rt = batch_log._load_request_times_module()
    path = point / "aiperf/profile_export.jsonl"
    exports = {r["metadata"]["x_request_id"]: r for r in map(json.loads, path.read_text().splitlines())}
    kept = []
    with closing(sqlite3.connect(point / "native")) as db:
        rt._credit_schema(db)
        db.execute("create table worker_prefixes(worker primary key,pid,last_seq,shutdown_mono_ns)")
        for p, bounds in enumerate([warm, batch_log._profile_bounds(point)]):
            for event, field, t in zip(("phase_start", "sending_stop", "phase_end"), ("start", "stop", "end"), bounds):
                db.execute(
                    "insert into events(phase_index,event,data) values(?,?,?)",
                    (p, event, json.dumps({field + "_ns": t})),
                )
        for p, num, rid, cancelled in requests:
            raw = 0 if p else None
            phase = "profiling" if p else "warmup"
            if rid in exports:
                r = exports[rid]
                r["metadata"].update(session_num=num, phase_index=raw, benchmark_phase=phase)
                kept.append(r)
                db.execute("insert into exports(phase_index,credit,request,included) values(?,?,?,?)", (p, num, rid, p))
            db.execute(
                """insert into attempts(phase_index,credit,request,content_count,cancelled,partial)
                          values(?,?,?,0,?,?)""",
                (p, num, rid, cancelled, cancelled),
            )
            events = dict(
                issue=dict(phase=phase, raw_phase_index=raw, credit=num, issued_ns=1, corr=rid, turn=0, root=1, seq=1),
                send=dict(header=rid, start_perf_ns=2, timestamp_ns=2),
                http_end=dict(
                    header=rid,
                    end_perf_ns=3,
                    first_chunk_perf_ns=None,
                    last_chunk_perf_ns=None,
                    ack_perf_ns=2,
                    chunks=0,
                    messages=0,
                    status=200,
                ),
                content=dict(arrivals_perf_ns=[], partial=cancelled),
                receive=dict(worker="w", output_tokens=None),
            )
            events["return"] = dict(output_tokens=None)
            for name, fields in events.items():
                db.execute(
                    "insert into events(phase_index,credit,event,data) values(?,?,?,?)",
                    (p, num, name, json.dumps(dict(event=name, mono_ns=4, **fields))),
                )
        db.commit()
    write(path, kept)


def write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def ts(point):
    streams = _ts_fixture(point)
    path = point / "events/device"
    path.mkdir()
    xid = "12345678-1234-4321-8901-123456789abc"
    credits(point, (7 * NS, 8 * NS, 9 * NS), [(0, 0, "peer", False), (1, 0, xid, False), (1, 1, "abort", True)])
    for dp in range(8):
        pid = 100 + dp
        control = streams[point / f"events/control-{dp}-{pid}.jsonl"]
        forward = streams[point / f"events/forward-{dp}-{pid}.jsonl"]
        emit = sidecar(streams, path, "tokenspeed", dp, pid, "device")
        if dp in (2, 3):
            for e in control:
                if e["index"] == 0:
                    e["wall_ns"] = e["mono_ns"] = (8 if dp == 2 else 6) * NS
        for e in control:
            if e["event"] == "verify" and dp == 0 and e["index"] in (3, 4):
                e["lengths"] = [2 if e["index"] == 3 else 0]
        ids = [r["id"] for r in control if r["event"] == "admit"]
        if ids:
            emit("forward_admit", 5 * NS, phase="serve", admissions=ids, after_index=0)
        for g in (1, 2, 3):
            emit("capture", 10 * NS, graph=g, operations=[dict(name="layer", stream=1)])
        for i in range(1, 6):
            f = next(r["forward"] for r in forward if r["forward"] and r["forward"]["index"] == i)
            a = next(r for r in control if r["event"] == "agreement" and r["index"] == i)
            t = f["mono_ns"]
            n = f["rows"]
            widths = {}
            ranges = []
            label = "other_prompt"
            if i == 4:
                f["decode"][1] = 96
                ranges.append(marker("decode", t + 1, graph=3, capacity=96, variant="default", live=n, query_rows=576))
                label = "decode_96"
            elif f["prefill"]:
                ranges.extend(
                    [
                        marker("encoder", t + 1, graph=1, capacity=8, live_rows=4),
                        marker("decoder", t + 1, graph=2, capacity=4, live_rows=1),
                    ]
                )
            if n:
                p = a["extends"][dp]
                ranges.append(marker("output_d2h", t + 1))
                before, after = ((4, 2) if i == 3 else (3, 0)) if not p else (1, 1)
                widths = dict(
                    acceptance=dict(
                        pre_stop=[before],
                        post_stop=[after],
                        ended=[int(before != after)],
                        extends=p,
                        prefill_outputs=p,
                        decode_width=6,
                    )
                )
            submit = dict(
                index=i,
                live=n,
                phase="serve",
                execute_ns=t - 1 if n else None,
                admissions=[1] * n,
                before=stamp(t),
                after=stamp(t + 2),
                query_rows=576 if i == 4 else None,
                selection=label,
                agreement=[a[k] for k in ("tokens", "sizes", "extends")],
            )
            emit("submit", t + 2, **submit)
            emit(
                "result",
                t + 6,
                index=i,
                error=None,
                last_pending_ns=t + 3,
                observed_ns=t + 5,
                ranges=ranges or [marker("idle", t + 1)],
                **widths,
            )
        if ids:
            emit("forward_release", 16 * NS, phase="serve", admissions=ids, after_index=5)
        emit("close", 16 * NS, dispatched=5, counts=dict(decode_96=1, other_prompt=4))
    return streams


def run(point, streams, engine="tokenspeed", *args):
    for path, rows in streams.items():
        write(path, rows)
    return batch_log.request_work_main(
        [
            str(point),
            "--engine",
            engine,
            "--ranks",
            "8",
            "--verify-rows",
            "6",
            "--events-dir",
            str(point / "events"),
            "--requests-out",
            str(point / "requests"),
            "--credit-db",
            str(point / "native"),
            "--device-local-tokens", "29822", "29824", "32768",
            "--device-db",
            str(point / "device.db"),
            "--served-revision",
            REV,
            "--forced",
            "3.51",
            "--replay-window",
            "2",
            "--grace-s",
            "0.25",
            *args,
        ]
    )


def test_local_tokens_required_for_device_join(tmp_path, capsys):
    with pytest.raises(SystemExit):
        run(tmp_path, {}, "tokenspeed", "--device-local-tokens", "0")
    assert "requires positive --device-local-tokens" in capsys.readouterr().err


def test_ts_join(tmp_path, capsys):
    assert run(tmp_path, ts(tmp_path)) == 0
    report = json.loads(capsys.readouterr().out)["device"]
    assert report["counts"]["linked"] == 3
    assert report["counts"]["cancelled"] == 1
    assert report["counts"]["never_selected"] == 2
    assert report["rows"]["verified_device_cut"] == 2 and report["rows"]["discarded_device_cut"] == 3
    with closing(sqlite3.connect(tmp_path / "device.db")) as db:
        selected = list(reader.ranges(db, tmp_path / "events", 3, 4))
        assert len(selected) == 8 and selected[0][3]["acceptance"]["pre_stop"] == [4]
        assert db.execute(
            "select i,category,pre_stop,post_stop,retained from members where dp=0 order by i"
        ).fetchall() == [
            (1, "prompt", 1, 1, 0),
            (2, "prompt", 1, 1, 1),
            (3, "verified", 4, 2, 2),
            (4, "discarded", 3, 0, 0),
        ]
        assert db.execute("select shape,previous,following from neighbors where i=4").fetchone() == ("decode_96", 3, 5)
        assert db.execute(
            "select dp,k,first_i,opportunities,upper_ns from admission where phase_index=1 and credit=0"
        ).fetchone() == (0, 1, 1, 0, NS - 2)
    rows = [json.loads(r) for r in (tmp_path / "requests").read_text().splitlines()]
    assert rows[0]["client"]["phase_index"] == 0 and rows[0]["attempt"]["phase_index"] == 1


def vllm(point):
    streams = _observer_point(point, startup=True)
    path = point / "events"
    (path / "device").mkdir(parents=True)
    xid = "12345678-1234-4321-8901-123456789abc"
    credits(
        point, (998 * NS, 999 * NS, 999900000000), [(0, 0, "warm", False), (1, 0, xid, False), (1, 1, "server-1", True)]
    )
    side = {}
    for dp in range(8):
        core, worker = streams[dp, "core"], streams[dp, "worker"]
        pid = core[0]["pid"]
        emit = sidecar(side, path / "device", "vllm", dp, pid, "core")
        methods = {}
        finish = {}
        base = 998 * NS
        for e in core:
            tag = e["phase"]
            if tag == "send" and e["method"] == "execute_model":
                finish[e["b"]] = {71: 999, 76: 1000, 81: 1001, 91: 1002, 101: 1003}[e["rpc"]] * NS
            if tag == "result":
                base = finish[e["b"]]
            t = e["mono_ns"] = base + e["seq"] * 1000
            e["wall_ns"] = t
            if tag == "receive":
                emit("arrival", t + 1, receive=e["seq"], wave=1, requested_rank=None)
                emit("dequeue", t + 5, receive=e["seq"], wave=1, start_ns=t - 40)
                emit("enqueue", t + 6, receive=e["seq"], wave=1, start_ns=t + 2)
                emit("handle", t + 7, receive=e["seq"], wave=1)
            elif tag == "add":
                emit("add", t + 1, key=e["seq"], start_ns=t - 5, max_tokens=6, status="WAITING", depths=[0, 1, 0, 0, 0])
            elif tag == "schedule":
                e["start_ns"] = t - 10
                keys = [r[0] for r in e["rows"]]
                emit(
                    "plan",
                    t + 1,
                    b=e["seq"],
                    depths=[0, len(keys), 0, 0, 0],
                    after=[len(keys), 0, 0, 0, 0],
                    waiting=[keys, [], []],
                    running=[],
                    deferred=[],
                    choices=[],
                    budget=32768,
                )
            elif tag == "send":
                e.update(start_ns=t - 2, end_ns=t - 1)
                methods[e["rpc"]] = e["method"]
            elif tag == "result":
                e.update(get_ns=[base, t - 10], update_ns=t - 9, updated_ns=t - 1)
                for row in e["rows"]:
                    row[2] = row[1]

        def close(e, reason, counts):
            e["mono_ns"] = e["wall_ns"] = 1005 * NS
            emit(
                "close",
                1005 * NS - 1,
                primary_seq=e["seq"] - 1,
                reason=reason,
                unread=e["pending"],
                primary_dropped=0,
                pending_outputs=[],
                interrupted=None,
                submitted=sum(counts.values()),
                results=sum(counts.values()),
                counts=counts,
            )

        close(core[-1], "drained", {})
        pid = worker[0]["pid"]
        emit = sidecar(side, path / "device", "vllm", dp, pid, "worker")
        desc = ["FULL", 96, 576, 6, 6, 1]
        emit("capture", 10, graph=1, kind="manager", desc=desc, operations=[])
        emit("clock", 998 * NS + 10000, before=stamp(998 * NS - 10000), after=stamp(998 * NS + 10000))
        counts = {}
        previous = None
        t = 990 * NS

        def begin(rpc, method):
            emit("rpc", t, rpc=rpc, method=method, reply_rank=0)

        def end(rpc, sample=False):
            emit("produced", t + 1, rpc=rpc, failed=False)
            emit("rpc_return", t + 2, rpc=rpc, start_ns=t)
            if sample:
                emit("get", t + 3, rpc=rpc)
                output = next(r for r in worker if r["phase"] == "output" and r["rpc"] == rpc)
                output.update(start_ns=t + 4, end_ns=t + 5)
            emit("response", t + 6, rpc=rpc, status="SUCCESS", start_ns=t + 5)
            emit("reply", t + 7, rpc=rpc, input_exception=False, start_ns=t + 2)

        # The first clock is logged at the first successful read, after compile.
        records = side[path / "device" / f"worker-{dp}-{pid}.jsonl"]
        clock = records.pop()
        for e in worker:
            if e["phase"] != "dispatch":
                continue
            d, rpc = e["seq"], e["rpc"]
            method = methods.get(rpc, "other")
            dummy = e["dummy"]
            startup = rpc == 7
            empty = not dummy and not e["tokens"]
            timer = None if empty else worker[d]
            i = timer["i"] if timer else None
            if startup:
                t += 1000
            else:
                t = (999 if i == 0 else 1000 if i is None else 1000 + i) * NS
            if rpc != previous:
                if previous == 7:
                    t0 = t
                    t = 997 * NS
                    end(7)
                    t = t0
                if clock and not startup:
                    records.append(clock)
                    clock = None
                begin(rpc, method)
            previous = rpc
            e.update(mono_ns=t + 1, wall_ns=t + 1)
            counts[method] = counts.get(method, 0) + 1
            sample = timer.get("sample_rpc") if timer else None
            kw = {}
            ranges = [marker("iteration", t + 12)]
            if timer:
                timer.update(mono_ns=t + 15, wall_ns=t + 15)
                kw["timer_ns"] = t + 14
            if sample is not None:
                kw.update(execute_return=stamp(t + 3), sample_entry=stamp(t + 11), sample_rpc=sample)
                if not startup:
                    t += 3
                    end(rpc)
                    t += 7
                    begin(sample, "sample_tokens")
                    t -= 10
                ranges.append(marker("sample_tokens", t + 12))
            votes, descriptors = [], []
            if i is not None:
                tokens = [3 if (i, x) in ((0, 2), (1, 0), (2, 1)) else 6 for x in range(8)]
                n = tokens[dp]
                timer["graph"] = ["FULL", 1, n, 96, 576]
                votes = [[tokens, [2] * 8, [6] * 8, [6] * 8, [0] * 8, [1] * 8, [0] * 8]]
                descriptors = [["target", 1, n, desc, [[576] * 8, 1, False, False]]]
                ranges.append(marker("full", t + 12, graph=1, desc=desc))
                pre = n == 3
                drafts = 0 if pre else 5
                kw.update(batch=[1, n, 96, 576, drafts, pre, not pre, True])
                if not dummy:
                    kw["inputs"] = dict(
                        order=[0],
                        slots=[17],
                        computed=[0],
                        prefill=[0 if pre else 8],
                        lengths=[3 if dp else 8],
                        scheduled=[n],
                        drafts=[drafts],
                        as_decode=None,
                        offsets=[0] + [n] * 96,
                        logits=[0, 1 + drafts],
                    )
            key = dict(dispatch=d, rpc=rpc, i=i)
            emit(
                "submit",
                t + 18,
                **key,
                method=method,
                before=stamp(t + 2),
                after=stamp(t + 17),
                dummy=dummy,
                empty=empty,
                votes=votes,
                descriptors=descriptors,
                **kw,
            )
            if sample is not None:
                key["sample_rpc"] = sample
            emit("result", t + 20, **key, ranges=ranges, observed_ns=t + 19, last_pending_ns=None, error=None)
            if not startup:
                t += 20
                end(sample or rpc, sample is not None)
        for e in worker:
            if e["phase"] in ("device", "output"):
                e["mono_ns"] = e["wall_ns"] = 1004 * NS + e["seq"]
        close(worker[-1], "shutdown", counts)
        for j, r in enumerate(records, 1):
            r["seq"] = j
    _write_observer_streams(path, streams)
    return side


def test_vllm_join(tmp_path, capsys):
    assert run(tmp_path, vllm(tmp_path), "vllm") == 0
    report = json.loads(capsys.readouterr().out)
    assert report["primary"]["ranks"]["0"]["startup_timers"] == 2
    assert report["device"]["counts"]["groups"] == 4
    with closing(sqlite3.connect(tmp_path / "device.db")) as db:
        sampled = list(reader.ranges(db, tmp_path / "events", 3, 4))
        assert len(sampled) == 8 and sampled[0][3]["sample_rpc"] == 105
        assert db.execute("select count(*) from launch where dp=0 and phase='startup'").fetchone() == (3,)
        assert db.execute("select count(*) from launch where phase='empty'").fetchone() == (1,)
        assert db.execute("select distinct phase from launch where i is null order by phase").fetchall() == [
            ("empty",), ("startup",)]
        assert list(reader.trace_candidates(db)) == [(3, "decode_96", {"missing_adjacent", "noninterior"})]
        assert db.execute("select pre_stop,post_stop,retained from members where dp=0 and i=3").fetchone() == (4, 2, 2)
        assert db.execute("select first_i,opportunities from admission where dp=0").fetchone() == (1, 0)


def event(rows, name, pos=0):
    return [e for e in rows if e["event"] == name][pos]


@pytest.mark.parametrize(
    "name,change,reason",
    [
        ("open", dict(capacity=False), "capacity"),
        ("open", dict(role=None), "aggregate"),
        ("open", dict(dp_rank=1), "rank"),
        ("open", dict(revision="b" * 40), "revision"),
        ("open", dict(peers=7), "peers"),
        ("forward_admit", dict(after_index=1), "queue"),
        ("forward_release", dict(admissions=[2]), "release"),
        ("capture", dict(graph=4), "generation"),
        ("capture", dict(operations=[dict(name="layer", error="capture_metadata")]), "capture"),
        ("submit", dict(phase="startup"), "phase"),
        ("submit", dict(admissions=[2]), "inactive"),
        ("submit", dict(live=2), "launch"),
        ("submit", dict(selection="mixed_full"), "selection"),
        ("submit", dict(agreement=None), "agreement"),
        ("submit", dict(execute_ns=None), "execution"),
        ("submit", dict(anchor=[2, 1, 1, 1]), "bracket"),
        ("submit", dict(seq=9), "sequence"),
        ("submit", dict(dropped=1), "drops"),
        ("result", dict(observed_ns=1), "bracket"),
        ("result", dict(last_pending_ns=1), "poll"),
        ("result", dict(error="marker_query"), "observer error"),
        ("close", dict(counts={}), "histogram"),
        ("close", dict(dispatched=4), "histogram"),
    ],
)
def test_ts_refuse(tmp_path, capsys, name, change, reason):
    streams = ts(tmp_path)
    event(streams[tmp_path / "events/device/device-0-100.jsonl"], name).update(change)
    with pytest.raises(SystemExit):
        run(tmp_path, streams, "tokenspeed", "--qualified-device-tail")
    assert reason in capsys.readouterr().err
    assert not (tmp_path / "device.db").exists() and not (tmp_path / "requests").exists()


@pytest.mark.parametrize(
    "change",
    [
        dict(pre_stop=[1]),
        dict(post_stop=[1]),
        dict(ended=[0]),
        dict(extends=1),
        dict(prefill_outputs=1),
        dict(decode_width=5),
        dict(pre_stop=[7]),
    ],
)
def test_stop_refuse(tmp_path, capsys, change):
    streams = ts(tmp_path)
    event(streams[tmp_path / "events/device/device-0-100.jsonl"], "result", 2)["acceptance"].update(change)
    with pytest.raises(SystemExit):
        run(tmp_path, streams)
    assert "stop" in capsys.readouterr().err


@pytest.mark.parametrize(
    "role,name,change,reason",
    [
        ("worker", "rpc", dict(method="execute_model"), "execute RPC"),
        ("worker", "result", dict(rpc=99), "result key"),
        ("worker", "submit", dict(dispatch=99), "primary dispatch"),
        ("worker", "clock", dict(before=stamp(90)), "anchor"),
        ("worker", "response", dict(status="FAILURE"), "RPC failure"),
        ("worker", "reply", dict(input_exception=True), "RPC failure"),
        ("worker", "get", dict(rpc=None), "RPC order"),
        ("worker", "capture", dict(desc=["FULL", 120, 720, 6, 6, 1]), "generation"),
        ("worker", "close", dict(primary_seq=0), "closure"),
        ("worker", "close", dict(pending_outputs=[1]), "closure"),
        ("core", "close", dict(reason="exit"), "closure"),
        ("core", "handle", dict(wave=8), "wave"),
        ("core", "plan", dict(depths=[0] * 5), "plan population"),
        ("core", "arrival", dict(receive=55), "missing arrival"),
    ],
)
def test_v_refuse(tmp_path, capsys, role, name, change, reason):
    streams = vllm(tmp_path)
    pid = 1 if role == "core" else 2
    event(streams[tmp_path / f"events/device/{role}-0-{pid}.jsonl"], name).update(change)
    with pytest.raises(SystemExit):
        run(tmp_path, streams, "vllm", "--qualified-device-tail")
    assert reason in capsys.readouterr().err


@pytest.mark.parametrize("bad", ["votes", "sample", "offset", "graph", "missing", "close", "identity", "phase"])
def test_wrong_peer_or_launch(tmp_path, capsys, bad):
    streams = vllm(tmp_path)
    path = tmp_path / "events/device/worker-1-12.jsonl"
    rows = streams[path]
    submit = event(rows, "submit", 2)
    if bad == "votes":
        submit["votes"][0][1][0] = 0
    elif bad == "sample":
        submit["sample_rpc"] += 1
    elif bad == "offset":
        submit["inputs"]["offsets"][1] += 1
    elif bad == "graph":
        event(rows, "result", 2)["ranges"].pop()
    elif bad == "missing":
        del streams[path]
    elif bad == "close":
        rows.pop()
    else:
        with closing(sqlite3.connect(tmp_path / "native")) as db:
            if bad == "identity":
                db.execute("update attempts set request='wrong' where phase_index=1 and credit=1")
            else:
                db.execute("update events set data='{\"stop_ns\":1}' where event='sending_stop'")
            db.commit()
    with pytest.raises(SystemExit):
        run(tmp_path, streams, "vllm", "--qualified-device-tail")
    assert not (tmp_path / "device.db").exists()


def test_core_cannot_receive_before_conversion(tmp_path, capsys):
    streams = vllm(tmp_path)
    path = tmp_path / "events/events-0-1.jsonl"
    rows = [json.loads(r) for r in path.read_text().splitlines()]
    first = next(r for r in rows if r["phase"] == "result")
    first["get_ns"] = [1001 * NS, 1001 * NS + 24]
    write(path, rows)
    with pytest.raises(SystemExit):
        run(tmp_path, streams, "vllm", "--qualified-device-tail")
    assert "sample conversion" in capsys.readouterr().err


def test_explicit_unread_tail(tmp_path, capsys):
    streams = vllm(tmp_path)
    path = tmp_path / "events/events-7-72.jsonl"
    rows = [json.loads(r) for r in path.read_text().splitlines()]
    assert rows.pop(-2)["i"] == 3
    rows[-1]["seq"] -= 1
    rows[-1]["pending"] = [3]
    write(path, rows)
    close = streams[tmp_path / "events/device/worker-7-72.jsonl"][-1]
    close["primary_seq"] -= 1
    close["unread"] = [3]
    log = tmp_path / "server.stdout.log"
    log.write_text("\n".join(log.read_text().splitlines()[:-1]))
    with pytest.raises(SystemExit):
        run(tmp_path, streams, "vllm")
    assert "unread_primary_timers" in capsys.readouterr().err
    assert run(tmp_path, streams, "vllm", "--qualified-device-tail") == 0
    summary = json.loads(capsys.readouterr().out)["device"]
    assert summary["qualified"] == dict(unread_primary_timers=1)
    with closing(sqlite3.connect(tmp_path / "device.db")) as db:
        assert db.execute("select complete from groups where i=3").fetchone() == (0,)
        assert db.execute("select timer_pending,pending from launch where i=3 and dp=7").fetchone() == (1, 0)


def test_pending_marker_and_worker_suffix(tmp_path, capsys):
    streams = ts(tmp_path)
    rows = streams[tmp_path / "events/device/device-2-102.jsonl"]
    result = event(rows, "result", -1)
    release = rows.pop(-2)
    rows.insert(-2, release)
    release["anchor"] = result["anchor"]
    release["seq"], result["seq"] = result["seq"], release["seq"]
    result.update(error="pending_at_close", observed_ns=None)
    del result["acceptance"]
    for r in result["ranges"]:
        del r["offset_ms"], r["duration_ms"]
    for r in rows[rows.index(result) :]:
        r["dropped"] = 1
    with closing(sqlite3.connect(tmp_path / "native")) as db:
        db.execute("insert into worker_prefixes values('worker',91,8,42)")
        db.commit()
    with pytest.raises(SystemExit):
        run(tmp_path, streams)
    assert "pending_markers" in capsys.readouterr().err
    assert run(tmp_path, streams, "tokenspeed", "--qualified-device-tail") == 0
    summary = json.loads(capsys.readouterr().out)["device"]
    assert summary["qualified"] == dict(pending_markers=1, client_worker_prefixes=1)
    assert summary["counts"]["completed"] == 39 and summary["rows"]["unknown_pre_stop"] == 1
    with closing(sqlite3.connect(tmp_path / "device.db")) as db:
        assert db.execute("select pre_stop,post_stop,ended from members where i=5").fetchone() == (None, 1, None)


def test_permutation_and_exact_shapes():
    for n in (29822, 29824, 32768):
        rows = [[9, 0, n - 6, True, 0, 0], [2, 50, 6, False, 5, 0]]
        batch = dict(
            batch=[2, n, 2, 32768, 5, True, False, False],
            inputs=dict(
                order=[1, 0],
                slots=[2, 0],
                computed=[50, 0],
                prefill=[50, 0],
                lengths=[50, 40000],
                scheduled=[6, n - 6],
                drafts=[5, 0],
                as_decode=[False, False],
                offsets=[0, 6, n],
                logits=[0, 6, 7],
            ),
        )
        assert reader.inputs(batch, rows, {2: 50, 9: 40000}) == rows[::-1]
        batch["inputs"]["offsets"][-1] = n + 2
        with pytest.raises(ValueError):
            reader.inputs(batch, rows, {2: 50, 9: 40000})
        label = reader.selection("serve", [[n] * 8, [2] * 8, [1] * 8], None, None)
        assert label == ("mixed_full" if n == 32768 else "other_prompt")
    assert reader.selection("serve", [[480] * 8, [80] * 8, [0] * 8], ["default", 120], 720) == "decode_120"
    assert reader.selection("serve", [[480] * 8, [80] * 8, [0] * 8], ["default", 120], 576) == "other_width"


def test_out_of_order_and_distinct_streams(tmp_path, capsys):
    streams = ts(tmp_path)
    rows = streams[tmp_path / "events/device/device-0-100.jsonl"]
    r1, r2 = [event(rows, "result", i) for i in (0, 1)]
    rows.remove(r1)
    rows.insert(rows.index(r2) + 1, r1)
    r1["anchor"] = r2["anchor"]
    r1["observed_ns"] = r2["observed_ns"]
    r1["ranges"].append(marker("fork_wait", r1["ranges"][0]["begin_ns"], peer=1))
    r1["ranges"][-1]["stream"] = 2
    for j, r in enumerate(rows, 1):
        r["seq"] = j
    assert run(tmp_path, streams) == 0
    with closing(sqlite3.connect(tmp_path / "device.db")) as db:
        assert db.execute("select result from launch where dp=0 and i=1").fetchone()[0] > r2["seq"]
        assert db.execute("select hi_ns from launch where dp=0 and i=1").fetchone()[0] == r1["observed_ns"]


@pytest.mark.parametrize("bad", ["offset", "clock", "error", "torn", "changed_shape", "pending_interrupted"])
def test_invalid_markers_or_closure(tmp_path, capsys, bad):
    streams = ts(tmp_path)
    path = tmp_path / "events/device/device-0-100.jsonl"
    rows = streams[path]
    row = event(rows, "result")
    if bad == "offset":
        row["ranges"][0]["offset_ms"] = 1
    if bad == "clock":
        row["anchor"][1] += 1000001
    if bad == "error":
        row["ranges"][0]["duration_ms"] = -1
    if bad == "changed_shape":
        event(rows, "result", 3)["ranges"][0]["graph"] = 1
    if bad == "pending_interrupted":
        row.update(error="pending_at_close", dropped=1)
    if bad == "torn":
        write(path, streams.pop(path))
        path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(SystemExit):
        run(tmp_path, streams, "tokenspeed", "--qualified-device-tail")
    assert not (tmp_path / "requests").exists()


@pytest.mark.parametrize("tokens", [(29822, 29824, 32768), (400,)])
def test_shape_counts_adjacent_groups(tmp_path, tokens):
    from types import SimpleNamespace

    with closing(sqlite3.connect(":memory:")) as db:
        r = reader.Reader(
            batch_log,
            db,
            SimpleNamespace(engine="tokenspeed", served_revision=REV, device_local_tokens=tokens),
            [("sending", 1, 1000), ("grace", 1000, 2000)],
        )
        r.low = r.high = 0
        for i, cap in enumerate((96, None, 120, 120), 1):
            for dp in range(8):
                live = 80 if cap else 2
                n = 480 if cap else [29822, 29824, 32768, 400, 400, 400, 400, 400][dp]
                rows = [[k + 1, 6, "verified", 3, 3, 3, 0, 0, k] for k in range(live)]
                if not cap:
                    rows[0] = [1, n - 6, "prompt", 1, 1, 1, 0, 0, 0]
                host = dict(before=stamp(i), after=stamp(i + 1), dispatch_wall=i)
                db.execute(
                    """insert into launch values(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        dp,
                        i,
                        i,
                        "serve",
                        "sending",
                        1,
                        2,
                        i,
                        i + 1,
                        0,
                        0,
                        live,
                        n,
                        int(cap is None),
                        cap,
                        cap * 6 if cap else None,
                        f"decode_{cap}" if cap else "mixed_full",
                        "[]",
                        json.dumps(host),
                        json.dumps(rows),
                    ),
                )
        r.reduce()
        local = {k: v for k, v in r.counts.items() if k.startswith("local_")}
        assert local == {f"local_{n}": 5 if n == 400 else 1 for n in tokens}
        assert db.execute("select shape,interior from neighbors order by i").fetchall() == [
            ("decode_96", 0),
            ("mixed_full", 1),
            ("decode_120", 1),
            ("decode_120", 0),
        ]


def drop_block(rows, first, count):
    del rows[first:first + count]
    for r in rows[first:]:
        r["dropped"] += count


def test_plan_gap_needs_independent_qualification(tmp_path, capsys):
    streams = vllm(tmp_path)
    rows = streams[tmp_path / "events/device/core-0-1.jsonl"]
    plan = event(rows, "plan")
    drop_block(rows, rows.index(plan), 1)
    with pytest.raises(SystemExit):
        run(tmp_path, streams, "vllm", "--qualified-device-tail")
    assert "sequence" in capsys.readouterr().err
    assert run(tmp_path, streams, "vllm", "--qualified-device-segments") == 0
    with closing(sqlite3.connect(tmp_path / "device.db")) as db:
        assert db.execute("select event,k from missing").fetchall() == [("plan", plan["b"])]
        assert db.execute("select complete from groups where i=1").fetchone() == (0,)
        assert db.execute("select count(*) from admission where credit is not null").fetchone() == (3,)


@pytest.mark.parametrize("damage", ["unexplained", "wrong_time", "bad_count", "worker"])
def test_segments_refuse_unreconciled_gaps(tmp_path, capsys, damage):
    streams = vllm(tmp_path)
    rows = streams[tmp_path / "events/device/core-0-1.jsonl"]
    if damage == "worker":
        rows = streams[tmp_path / "events/device/worker-0-2.jsonl"]
        drop_block(rows, rows.index(event(rows, "result")), 1)
    else:
        j = rows.index(event(rows, "plan"))
        drop_block(rows, j, 1)
        if damage == "unexplained":
            for r in rows[j:]:
                r["seq"] += 1
                r["dropped"] += 1
        elif damage == "wrong_time":
            rows[j - 1]["anchor"] = rows[j]["anchor"]
        else:
            rows[j]["dropped"] = 0
    with pytest.raises(SystemExit):
        run(tmp_path, streams, "vllm", "--qualified-device-segments")
    assert not (tmp_path / "device.db").exists()


def test_population_release_and_reselection():
    records = [
        dict(phase="add", prompt=9),
        dict(phase="add", prompt=12),
        dict(phase="schedule", admitted=[[1, 0, 0, [2, 0, 7]]], preempted=[], rows=[[1, 2, 3, True]]),
        dict(phase="schedule", admitted=[], preempted=[1], rows=[]),
        dict(phase="schedule", admitted=[[1, 1, 0, None]], preempted=[], rows=[[1, 0, 9, True]]),
        dict(phase="finish", rows=[[2, "cancelled"]], reason="FINISHED_ABORTED"),
        dict(phase="result", rows=[[1, 0, 0, 1, 1, 1, "LENGTH"]], extra=[]),
    ]
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("create table transition(dp,seq,pos,mono,wall,window,k,action,n,detail,waiting,active)")
        reader._transitions(db, 1, (dict(r, seq=i, mono_ns=i, wall_ns=i) for i, r in enumerate(records, 1)),
                            lambda t: "sending")
        assert db.execute("select action,waiting,active from transition").fetchall() == [
            ("add", 1, 0), ("add", 2, 0), ("select", 1, 1), ("first", 1, 1), ("preempt", 2, 0),
            ("select", 1, 1), ("later", 1, 1), ("release", 0, 1), ("release", 0, 0),
        ]


@pytest.mark.parametrize("damage", [None, "conversion", "successor", "pending", "gap_count"])
def test_paired_gap_support(tmp_path, damage):
    from collections import Counter
    from types import SimpleNamespace

    opts = SimpleNamespace(engine="vllm", served_revision=REV, qualified_device_segments=True)
    with closing(sqlite3.connect(":memory:")) as db:
        r = reader.Reader(batch_log, db, opts, [])
        r.dp, r.absent, r.lost_calls = 0, {}, {}
        r.holes = [[99, 1000, 1200, 26 if damage == "gap_count" else 25]]
        pending = {}
        for i in range(4):
            d, rpc = 4 * i + 1, 20 + 2 * i
            dispatch = dict(seq=d, rpc=rpc, dummy=False, mono_ns=800 + 100 * i)
            timer = dict(i=i, sample_rpc=rpc + 1, mono_ns=810 + 100 * i)
            if i < 2:
                submit = dict(i=i, seq=i + 60, rpc=rpc, sample_rpc=rpc + 1, dispatch=d)
                pending[d] = submit, timer, dispatch, None
            else:
                db.execute("insert into dispatch values(?,?,?)", (d, json.dumps(dispatch), json.dumps(timer)))
            r.stage("timer", i, [10, 20])
        for rpc in (23, 25):
            r.stage("output", rpc, dict(start_ns=999 if damage == "conversion" else 1010, end_ns=1100, mono_ns=1101))
        if damage == "pending":
            pending.pop(1)
        e = dict(_break=("response", 22), event="submit", rpc=26, sample_rpc=27, dispatch=13,
                 method="execute_model", empty=False, i=4 if damage == "successor" else 3)

        def check():
            d = r.paired_gap(e, pending, Counter(), 23)
            r.check_holes()
            return d

        if damage:
            with pytest.raises(ValueError):
                check()
            return
        assert check() == 9
        assert r.excluded == {0, 1, 2, 3} and not pending
        assert db.execute("select i,submit from unsupported order by i").fetchall() == [(0, 60), (1, 61), (2, None)]
        assert db.execute("select count(*) from missing").fetchone() == (25,)
        assert db.execute("select count(*) from launch").fetchone() == (0,)
        assert r.lost_calls[27] == {"rpc"}


@pytest.mark.parametrize("offset,logged,ok", [(1, True, True), (-1, True, False), (1, False, False)])
@pytest.mark.parametrize("engine", ["vllm", "tokenspeed"])
def test_final_scrape(tmp_path, capsys, offset, logged, ok, engine):
    streams = (ts if engine == "tokenspeed" else vllm)(tmp_path)
    path = tmp_path / "aiperf/server_metrics_export.json"
    metrics = json.loads(path.read_text())
    metrics.update(schema_version="1.1", aiperf_version="1.0.14")
    metrics["summary"]["phase_time_ranges"]["warmup"]["end_ns"] += offset
    path.write_text(json.dumps(metrics))
    if logged:
        with (path.parent / "aiperf.log").open("a") as log:
            print("Server Metrics: Warmup complete, capturing final warmup metrics", file=log)
    if ok:
        assert run(tmp_path, streams, engine) == 0
        report = json.loads(capsys.readouterr().out)
        native = 9 * NS if engine == "tokenspeed" else 999900000000
        assert report["metrics_warmup_end_ns"] == native + 1
        assert report["native_warmup_end_ns"] == report["device"]["windows_ns"][0][-1] == native
    else:
        with pytest.raises(SystemExit):
            run(tmp_path, streams, engine)
        assert "without a final warmup scrape" in capsys.readouterr().err


def test_abort_queue():
    e = dict(event="enqueue", seq=7, start_ns=10, anchor=stamp(20), abort=[3, None, 3])
    assert list(reader._abort_rows(4, e)) == [
        (4, 7, 0, "enqueue", 3, 10, 20),
        (4, 7, 1, "enqueue", None, 10, 20),
        (4, 7, 2, "enqueue", 3, 10, 20),
    ]
    with pytest.raises(ValueError, match="invalid abort interval"):
        list(reader._abort_rows(4, dict(e, event="dequeue", start_ns=21)))

@pytest.mark.parametrize("phase", [0, 1])
def test_native_start_mismatch(tmp_path, capsys, phase):
    streams = ts(tmp_path)
    with closing(sqlite3.connect(tmp_path / "native")) as db:
        db.execute("update events set data=json_object('start_ns',1) where phase_index=? and event='phase_start'", (phase,))
        db.commit()
    with pytest.raises(SystemExit):
        run(tmp_path, streams, "tokenspeed", "--qualified-device-tail")
    assert "native phase boundaries differ" in capsys.readouterr().err


def test_hold_history():
    from types import SimpleNamespace

    class Policy:
        hold = False

        def update(self, rows):
            self.hold = bool(rows[0][5])
            return "idle" if self.hold else "no_decode"

        def reset(self):
            self.hold = False

    limits = SimpleNamespace(ranks=8, budget=32768, slots=160)
    rows = [[0, 0.01, 0, 0, 0, 0, 0]] * 8
    idle = dict(event="hold", running=True, dummy=True, rows=[[0, 0.01, 0, 0, 0, 1, 0], *rows[1:]], reason="idle", hold=True)
    plan = dict(event="plan", b=42, seq=7, anchor=stamp(12), hold=True, running=[], capacity=160, budget=32768)
    records = [dict(event="idle", idle=True), dict(event="hold", running=False, dummy=False, rows=rows, reason="no_decode", hold=False),
               dict(event="idle", idle=True), idle, idle, plan,
               dict(plan, seq=8, b=43, running=[[1, 35, 35, 1, 2]])]

    def check(events):
        return reader._hold_history(events, Policy(), {7: (17, 42, 10, True), 8: (18, 43, 11, False)}, limits=limits)

    modes, counts, hist = check(records)
    assert modes == {17: "allow", 18: "defer"} and counts["held_positive"] == 1
    assert hist["updates"] == 3 and hist["resets"] == [1] and counts["dummy_updates"] == 2
    with pytest.raises(ValueError, match="uncorroborated resets"):
        check([records[0], dict(records[1], running=True), *records[2:]])
    with pytest.raises(ValueError, match="uncorroborated resets"):
        check(records[:2] + records[3:])
    with pytest.raises(ValueError, match="policy divergence"):
        check([dict(idle, reason="wait")])
    with pytest.raises(ValueError, match="plan disagrees"):
        check([idle, dict(plan, hold=False)])
    with pytest.raises(ValueError, match="wrong launch"):
        check([idle, dict(plan, b=41)])
    with pytest.raises(ValueError, match="missing plan"):
        check(records[:-1])


def test_served_hold_policy():
    import os
    from pathlib import Path

    with pytest.raises(ValueError, match="unsupported"):
        reader._hold_class(Path(__file__))
    if "VLLM_HOLD_SOURCE" not in os.environ:
        pytest.skip("requires the locked vLLM source")
    cls = reader._hold_class(Path(os.environ["VLLM_HOLD_SOURCE"]))
    policy = cls(3.0, 0.16, 32768, 32768, 6, 0)
    decode = [[1, 0.01, 0, 0, 0, 1, 0]] * 8
    mixed = [[1, 0.20, 3000, 0, 0, 1, 0]] * 8
    assert policy.update(decode) == policy.update(decode) == "cold"
    assert policy.update(mixed) == "idle" and policy.hold
    policy.reset()
    assert not policy.hold
    assert policy.update([[0, 1, 0, 1, 5, 0, 1], *decode[1:]]) == "no_local_decode"
    assert policy.update([[0, 0.01, 0, 1, 5, 1, 1]] * 8) == "wait"
    assert policy.update([[0, 3, 0, 1, 5, 1, 1]] * 8) == "deadline"


def test_hold_history_consensus_join(tmp_path):
    from types import SimpleNamespace

    stream = tmp_path / "device"
    stream.mkdir()
    path = stream / "core-5-100.jsonl"
    e = dict(rank=5, pid=100, role="core", event="hold", seq=7, anchor=stamp(12), start_ns=11, rpc=42)
    path.write_text(json.dumps(e) + "\n")
    summary = dict(streams={"5/core": {"pid": 100}}, revision=REV)
    limits = SimpleNamespace(ranks=8)
    send = dict(phase="send", method="execute_dummy_batch", rpc=42)
    sync = dict(phase="consensus", mono_ns=10, running=False, rpc=42)
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("create table source(dp,role,seq,event,byte,mono)")
        db.execute("insert into source values(5,'core',7,'hold',0,12)")

        def joined(*primary):
            owner = SimpleNamespace(_observer_events=lambda *args: iter(primary))
            return list(reader._policy_records(owner, db, tmp_path, summary, 5, limits=limits))

        assert joined(send, sync) == [dict(e, running=False, dummy=True)]
        with pytest.raises(ValueError, match="wrong primary"):
            joined(send, dict(sync, rpc=43))
        with pytest.raises(ValueError, match="wrong primary"):
            joined(send, dict(sync, mono_ns=12))
        with pytest.raises(ValueError, match="missing primary"):
            joined(send)
        with pytest.raises(ValueError, match="missing hold"):
            joined(send, sync, sync)

        db.execute("update source set event='open'")
        opened = dict(e, event="open", revision=REV, peers=8)
        path.write_text(json.dumps(opened) + "\n")
        assert joined() == [opened]
        path.write_text(json.dumps(dict(opened, peers=7)) + "\n")
        with pytest.raises(ValueError, match="wrong policy recording"):
            joined()


def _cache_journal():
    events = [
        "0 empty 1 9 9999 1 256 0 160 160 32768 0 6 4 8192 0 0",
        "0 group 0 1 64 4 3 1 128 0 1 1 0",
        "0 group 1 0 128 5 4 1 0 0 0 1 0",
        "0 group 2 0 64 9 8 1 0 0 0 1 0",
        "0 group 3 1 2 9 8 1 2 0 1 1 0",
        "1 submit 257 999 256", "1 page 256 1 2", "1 end 257 5 6",
        "1 estimate 256", "1 missing 256 256 6", "1 hit 0 0 0", "2 ready 256 1 2",
    ]
    for gen in range(1, 7):
        group, slot = (1, gen-1) if gen <= 2 else (2, gen-3)
        events.extend([f"2 alloc {gen} {group} 1 {slot}",
                       f"2 publish {gen} {group} {slot} {slot} 1 1 1 2"])
    events.extend(["0 plan 0 1 0 160 0", "2 refs 1 2", "0 plan 1 1 0 160 0", "1 lookup 999 256", "1 missing 256 256 0", "1 hit 256 256 256",
                   "1 admit 256 128 1 1", "2 refs 1 1", "0 victim 1 1 0 1 0 0 0 0 0 0 0 0 0 0",
                   "0 evict 1", "0 remove 1", "0 refs 1 0", "3 submit 257 999 256", "3 page 256 1 2",
                   "3 end 257 5 6", "3 lookup 999 256", "3 missing 256 256 2", "3 hit 0 0 0",
                   "3 admit 0 0 257 2", "0 close"])
    return "".join(f"{i} {v}\n" for i, v in enumerate(events, 1))


def test_ordered_cache(tmp_path):
    import subprocess
    from pathlib import Path

    binary = tmp_path / "reader"
    subprocess.run(["g++", "-std=c++17", "-O2", Path(reader.__file__).with_name("_request_cache.cpp"),
                    "-o", binary], check=True)
    raw = _cache_journal()
    args = ("9", "160", "32768", "6", "8192", "128", "2")

    def run(data, expected=args):
        return subprocess.run([binary, *expected], input=data, text=True, capture_output=True)

    result = run(raw)
    assert result.returncode == 0, result.stderr
    assert "c possible_pressure 1\n" in result.stdout
    assert "c max_active_bound 1\n" in result.stdout
    assert "a 1 1 0 256 0 256 256 256 256 256 256\n" in result.stdout
    assert "a 3 1 0 0 256 256 256 0 0 256 0\n" in result.stdout
    for invalid in (raw[:-1], raw.replace("refs 1 1", "refs 1 3"), raw.replace("hit 256", "hit 0"),
                    raw.replace("missing 256 256 2", "missing 256 256 0"), raw.replace("page 256 1 2", "page 256 1 3")):
        assert run(invalid).returncode == 2

    for invalid in (args[:1], (*args[:-1], "0"), (*args[:-1], "2x")):
        assert run(raw, invalid).returncode == 2
    for i in range(len(args)):
        wrong = (*args[:i], str(int(args[i])+1), *args[i+1:])
        assert run(raw, wrong).returncode == 2
    for old, new in (("160 160", "160 161"), ("256 0 160", "128 0 160"), ("group 1 0 128", "group 1 0 64"),
                     ("8192 0 0", "8192 1 0"), ("admit 256 128", "admit 256 64")):
        assert run(raw.replace(old, new)).returncode == 2
    other = (raw.replace("160 160 32768 0 6 4 8192", "80 80 4096 0 4 4 1024")
             .replace("0 160 0", "0 80 0").replace("1 128 0 1", "1 64 0 1").replace("admit 256 128", "admit 256 64"))
    assert run(other, ("9", "80", "4096", "4", "1024", "64", "2")).returncode == 0


def test_cache_retention(tmp_path):
    import subprocess
    from pathlib import Path

    binary = tmp_path / "reader"
    subprocess.run(["g++", "-std=c++17", "-O2", Path(reader.__file__).with_name("_request_cache.cpp"),
                    "-o", binary], check=True)
    args = [binary, "9", "160", "32768", "6", "8192", "128", "2", "--retention"]
    events = [
        "0 empty 1 9 9999 6 256 0 160 160 32768 0 6 4 8192 0 0",
        "0 group 0 1 64 19 3 1 128 0 1 1 0",
        "0 group 1 0 128 13 2 1 0 0 0 1 0",
        "0 group 2 0 64 25 4 1 0 0 0 1 0",
        "0 group 3 1 2 49 8 1 2 0 1 1 0",
    ]

    def publish(gen, group, parent, slot, offset, tag=1):
        events.extend([f"0 alloc {gen} {group} {parent} {slot}", f"0 refs {gen} 2",
                       f"0 publish {gen} {group} {offset} 0 1 1 {tag} 2", f"0 refs {gen} 1"])

    def acquire(req, first):
        events.extend([f"{req} submit 257 999 256", f"{req} page 256 1 2", f"{req} end 257 5 6",
                       f"{req} lookup 999 256", f"{req} missing 256 256 0", f"{req} hit 256 256 256"])
        for gen in (first, 2, 3, 4, 5, 6):
            events.extend([f"{req} refs {gen} 2", f"{req} reuse {gen}"])
        events.append(f"{req} admit 256 128 1 1")
        events.extend(f"{req} refs {gen} 1" for gen in (first, 2, 3, 4, 5, 6))

    publish(1, 1, 1, 0, 0)
    publish(2, 1, 2, 0, 1)
    for i in range(4):
        publish(3+i, 2, 3, i, i)
    acquire(1, 1)
    # Keep the idle gap until the second acquisition. A seventh indexed
    # block never hits. Pin it and reserve both replay groups in that gap.
    publish(7, 1, 1, 1, 0, tag=9)
    events.extend(["0 refs 7 2", "0 alloc 8 0 4 0", "0 alloc 9 3 5 0", "0 refs 7 1"])
    acquire(2, 1)
    events.extend(["0 remove 1", "0 refs 1 0"])
    publish(10, 1, 1, 0, 0)
    acquire(3, 10)
    events.append("0 close")
    raw = "".join(f"{i} {v}\n" for i, v in enumerate(events, 1))

    def run(text):
        path = tmp_path / "cache.log"
        path.write_text(text)
        with path.open() as stream:
            return subprocess.run(args, stdin=stream, text=True, capture_output=True)

    result = run(raw)
    assert result.returncode == 0, result.stderr
    header, future, indexed, held = result.stdout.splitlines()[:4]
    assert header == "EXPERIMENT 3 2 4 8 0 3 4 0 0 1 0 0"
    assert future.split()[2:10] == "2 3 16 3 0 2 1 0".split()
    assert indexed.split()[2:4] == ["3", "3"]
    assert held.split()[2:4] == ["5", "5"]
    assert held.split()[6:26] == "1 3 4 1 1 0 0 1 0 0 0 0 0 2 4 0 0 1 0 0".split()
    for bad in (raw.replace("reuse 10", "reuse 1"), raw.replace("reuse 2", "reuse 1"),
                raw.replace("reuse 6", "settle 6"), raw.replace("alloc 2 1 2", "alloc 2 1 1"),
                raw.replace("alloc 8 0 4", "alloc 8 0 1"), raw.replace("25 4 1", "26 4 1"),
                raw.replace("remove 1", "move 1 8"), raw.replace("refs 7 2", "refs 7 3"), raw[:-1]):
        assert run(bad).returncode == 2


def test_cache_dispatch_and_final_bit():
    import e2e_decompose as ed

    control = [dict(event="admit", id=1, prompt=257), dict(event="dispatch", idle=True, index=1),
               dict(event="dispatch", idle=False, index=2, rows=[[1]], input=[129], prompt=[257],
                    prefix=[128], replay=[128])]
    rows = (b"s 1 257\np 0 1 160\np 0 1 160\np 1 1 160\na 1 1 0 256 0 256 256 256 256 256 0\n"
            b"b 1 1\nr 1 129 128 128\nc close 1\nc row 1\nc plan 3\nz 80\n")
    rank = reader._cache_rank(control, iter(rows.splitlines(True)))
    assert rank["claims"][1]["first"] == 2
    with pytest.raises(ValueError, match="cache row"):
        reader._cache_rank(control, iter(rows.replace(b"128 128", b"129 127").splitlines(True)))
    peer = dict(plans=[[0, 0, 160, 0, 0], [0, 0, 160, 1, 0], [0, 0, 160, 2, 0]])
    data = dict(engine="T", ranks=[dict(rounds=[[1, 1, 1, 0, 0, 0], [2, 2, 2, 0, 0, c]]) for c in (1, 0)])
    from types import SimpleNamespace
    limits = SimpleNamespace(ranks=2)
    modes, audit = ed.journal_permissions([rank, peer], data, limits=limits)
    assert modes == [{1: "unknown", 2: "group"}, {1: "unknown", 2: "unknown"}]
    assert audit["groups"]["unindexed"] == audit["groups"]["unknown_pending"] == audit["total"]["local_veto"] == 1
    for r in (rank, peer):
        r["counts"] = dict(parents=10, max_active_bound=9)
    _, audit = ed.journal_permissions([rank, peer], data, limits=limits, hold_us=1)
    assert audit["groups"]["closed"] == audit["groups"]["unindexed_closed"] == 1
    peer["plans"][2][1] = 1
    with pytest.raises(ValueError, match="fresh demand"):
        ed.journal_permissions([rank, peer], data, limits=limits)
    peer["counts"]["max_active_bound"] = 10
    _, audit = ed.journal_permissions([rank, peer], data, limits=limits)
    assert audit["groups"]["unknown_pending"] == audit["total"]["veto_demand"] == 1
    assert not audit["groups"]["closed"]


def test_local_permission_hold_boundary():
    from types import SimpleNamespace
    from e2e_decompose import journal_permissions

    cache = [dict(plans=[[1, 1, 1, 1, 1], [0, 0, 1, 2, 0], [1, 1, 1, 3, 0]])]
    rounds = [[1, 1, 2, 0, 1, 1], [2, 1069000000, 1069000001, 1, 0, 0], [3, 1069000002, 1069000003, 1, 0, 0]]
    data = dict(engine="T", ranks=[dict(rounds=rounds)])
    for gate, key in [(1069000000, "early_open"), (1069000001, "late_open")]:
        rounds[1][1] = gate
        modes, audit = journal_permissions(cache, data, limits=SimpleNamespace(ranks=1), hold_us=1069000)
        assert modes == [{1: "group", 2: "unknown", 3: "group"}]
        assert audit["groups"][key] == audit["total"]["allowed_empty"] == 1


def test_cache_work_keeps_replay_and_cancellations():
    from types import SimpleNamespace

    cache = [dict(claims={1: dict(length=512, hit=256, estimate=0, prior=256, ready=256, ever=256,
                                 one=256, two=256, full=512)})]
    link = dict(dp=0, key=1, labels=["abort", "profile"], work=dict(prompt=512, cached=256, replay=128, scheduled=384))
    limits = SimpleNamespace(window=128)
    totals = reader.cache_work(cache, [json.dumps(link)], limits=limits)["profile"]
    assert totals["hit"]["inputs"] == 384
    assert totals["estimate"]["excess"] == 128
    assert totals["full"]["shortfall"] == 256
    assert totals["full"]["invalid"] == 1
    link["work"]["cached"] = 0
    with pytest.raises(ValueError, match="terminal service"):
        reader.cache_work(cache, [json.dumps(link)], limits=limits)
