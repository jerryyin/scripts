#!/usr/bin/env python3
"""CPU tests for stack_sample.py (pytest). The live test attaches py-spy to a Python child it starts."""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stack_sample  # noqa: E402

PY_SPY = stack_sample.PY_SPY


def _rec(t, pid, frames, error=None, tid=1, name="MainThread"):
    return {"t": t, "utc": stack_sample.utc(t), "pid": pid, "comm": "python3", "error": error,
            "threads": [] if error else [{"os_thread_id": tid, "name": name, "frames": frames}]}


def test_summary_groups_identical_top_frames_into_runs() -> None:
    # frames below the top --frames do not split a run
    recs = [_rec(100.0 + i, 7, ["a (x.py:1)", "b (x.py:2)", f"c{i} (x.py:3)"]) for i in range(2)]
    recs += [_rec(102.0 + i, 7, ["wait (dist.py:9)", "step (run.py:5)"]) for i in range(30)]  # a 30 s stall
    recs += [_rec(132.0, 7, [], error="py-spy could not attach")]
    runs = stack_sample.summarize(recs, frames=2, interval=1.0)
    assert [r["samples"] for r in runs] == [2, 30, 1]
    stall = runs[1]
    assert stall["frames"] == ["wait (dist.py:9)", "step (run.py:5)"] and stall["duration_s"] == 30.0
    assert stall["start_utc"] == stack_sample.utc(102.0) and stall["end_utc"] == stack_sample.utc(131.0)
    assert runs[2]["frames"] == ["<dump failed>"]
    assert stack_sample.guess_interval(recs) == 1.0


def test_find_targets_by_process_group_and_comm() -> None:
    me = os.getpid()
    pgid = os.getpgid(0)
    found = stack_sample.find_targets([pgid], [], None)
    assert me in found and found[me]["pgid"] == pgid
    assert me not in stack_sample.find_targets([pgid], [], r"^no-such-comm$")
    assert me not in stack_sample.find_targets([pgid], [], None, exclude={me})


def test_native_with_nonblocking_is_refused() -> None:
    with pytest.raises(SystemExit):
        stack_sample.main(["run", "--pid", "1", "--native", "--nonblocking", "--duration", "1", "--out", "/dev/null"])


def test_attach_failure_is_reported(tmp_path) -> None:
    """A py-spy that cannot attach: every record carries the error, the run exits 2 and names ptrace."""
    fake = tmp_path / "py-spy"
    fake.write_text("#!/bin/sh\necho 'Error: Failed to suspend process: Operation not permitted (os error 1)' >&2\nexit 1\n")
    fake.chmod(0o755)
    out = tmp_path / "s.jsonl"
    child = subprocess.Popen(["sleep", "30"])
    try:
        rc = stack_sample.main(["run", "--pid", str(child.pid), "--py-spy", str(fake), "--interval", "0.1",
                                "--duration", "0.35", "--out", str(out)])
    finally:
        child.kill()
        child.wait()
    recs = [json.loads(x) for x in out.read_text().splitlines()]
    assert rc == 2 and len(recs) >= 2
    assert all(r["rc"] == 1 and "ptrace refused" in r["error"] for r in recs)


@pytest.mark.skipif(not shutil.which(PY_SPY) and not os.path.exists(PY_SPY), reason="py-spy not installed")
def test_live_dump_of_a_sleeping_child(tmp_path) -> None:
    """Start a Python process (own process group) that sleeps in inner(); sample its group; one long run."""
    code = textwrap.dedent("""
        import time
        def inner():
            time.sleep(60)
        def outer():
            inner()
        outer()
    """)
    child = subprocess.Popen([sys.executable, "-c", code], start_new_session=True)
    try:
        time.sleep(0.5)
        out, stop = tmp_path / "s.jsonl", tmp_path / "stop"
        # bounded by the stop file, created after ~2 s
        threading.Timer(2.0, stop.touch).start()
        rc = stack_sample.main(["run", "--pgid", str(child.pid), "--interval", "0.5", "--duration", "10",
                                "--stop-file", str(stop), "--out", str(out), "--py-spy", PY_SPY])
        recs = [json.loads(x) for x in out.read_text().splitlines()]
        if all(r["error"] for r in recs):
            pytest.skip(f"py-spy cannot attach here: {recs[0]['error']}")
        assert rc == 0 and 3 <= len(recs) <= 6 and {r["pid"] for r in recs} == {child.pid}
        runs = stack_sample.summarize(recs, frames=3, interval=0.5)
        assert len(runs) == 1 and runs[0]["frames"][0].startswith("inner (") and runs[0]["samples"] == len(recs)
        assert runs[0]["frames"][1].startswith("outer (")
    finally:
        os.killpg(child.pid, signal.SIGTERM)
        child.wait()


def test_classify_counts_first_matching_class_and_splits_one() -> None:
    fwd = "forward-loop"
    recs = [
        _rec(1.0, 7, [], name=fwd),
        _rec(1.2, 7, ["JITFunction.run (jit.py:1)", "Model.forward (m.py:2)"], name=fwd),
        _rec(1.4, 7, ["mm (g.py:3)", "Model.forward (m.py:2)", "replay_wrapper (w.py:1)"], name=fwd),
        _rec(1.6, 7, ["CUDAGraph.replay (g.py:4)"], name=fwd),
        _rec(1.7, 7, ["poll (x.py:5)"], name=fwd),
        _rec(1.8, 7, ["poll (x.py:5)"], name="MainThread"),
        _rec(1.9, 7, [], error="py-spy could not attach"),
    ]
    # first match wins: the mm sample matches both regexes and counts as eager
    out = stack_sample.classify_samples(
        recs, [("eager", r"Model\.forward"), ("replay", r"replay")],
        [("launch", r"JITFunction\.run")], split_class="eager", thread_regex="forward")
    assert out["samples"] == 5 and out["failed_dumps"] == 1
    assert out["classes"] == {"eager": 2, "no Python frame": 1, "other": 1, "replay": 1}
    assert out["subclasses"] == {"launch": 1, "other": 1}
    assert out["top_innermost"] == {"JITFunction.run": 1, "mm": 1}
    window = stack_sample.classify_samples(recs, [("eager", "forward")], thread_regex="forward",
                                           since=1.3, until=1.65)
    assert window["samples"] == 2 and window["classes"] == {"eager": 1, "other": 1}


def test_classify_cli_window_and_argument_checks(tmp_path, capsys) -> None:
    stacks = tmp_path / "stacks.jsonl"
    recs = [_rec(100.0 + i, 7, ["CUDAGraph.replay (g.py:4)"] if i % 2 else ["step (s.py:1)"]) for i in range(10)]
    stacks.write_text("".join(json.dumps(r) + "\n" for r in recs))
    out_json = tmp_path / "classes.json"
    # --since/--until are ISO times compared as times (a whole second without fraction included)
    rc = stack_sample.main(["classify", str(stacks), "--class", r"replay=CUDAGraph\.replay",
                            "--since", stack_sample.utc(102.0).replace(".000000", ""),
                            "--until", stack_sample.utc(105.0), "--out-json", str(out_json)])
    assert rc == 0
    got = json.loads(out_json.read_text())
    assert got["samples"] == 4 and got["classes"] == {"other": 2, "replay": 2}
    assert "4 thread samples" in capsys.readouterr().out
    for bad in (["--class", "noequals"], ["--class", "a=("], ["--class", "a=x", "--split-class", "b"]):
        with pytest.raises(SystemExit) as e:
            stack_sample.main(["classify", str(stacks), *bad])
        assert e.value.code == 2
