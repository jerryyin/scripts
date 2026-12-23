"""CPU tests for numa_placement.py on a recorded host tree (fixtures/numa/; no GPU, no live /sys or /proc read).

The tree holds a recorded NUMA check of an 8x MI355X host: host
nodes 0 (0-63,128-191) and 1 (64-127,192-255), numa_balancing 0, zone_reclaim_mode 0; three of its GPUs, KFD nodes
2-4 at PCI 05:00, 15:00 and 85:00 (location_id 1280, 5376, 34048) whose DRM cards enumerate in another order
(card1 05:00, card2 85:00, card3 15:00; card0 a BMC display without numa_node), 15:00's local_cpulist changed to
0-255 to be flagged; and two rank processes of one server group (pgid 2597000) with rank dp0's and dp4's pages per
node as recorded (53,647,342 / 853,260 and 447,377 / 54,049,753), split over mappings, plus an unrelated process. Run: cd profiling && python3 -m pytest -q -p no:cacheprovider test_numa_placement.py
"""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numa_placement  # noqa: E402

TREE = HERE / "fixtures" / "numa"
SYS, PROC = str(TREE / "sys"), str(TREE / "proc")


def test_parse_cpulist() -> None:
    assert numa_placement.parse_cpulist("0-2,5,7-8") == {0, 1, 2, 5, 7, 8}
    assert numa_placement.parse_cpulist("") == set() and numa_placement.parse_cpulist(None) == set()


def test_pci_address_from_kfd_location_id() -> None:
    assert numa_placement.pci_address(0, 1280) == "0000:05:00.0"
    assert numa_placement.pci_address(0, 62720) == "0000:f5:00.0"
    assert numa_placement.pci_address(1, 0x8b) == "0001:00:11.3"


def test_gpus_in_hip_order_joined_to_their_cards() -> None:
    r = numa_placement.gpus(SYS, PROC, environ={"HIP_VISIBLE_DEVICES": "0,1,2"})
    assert [(g["ordinal"], g["kfd_node"], g["pci"], g["card"], g["numa_node"], g["local_cpulist_is_node"])
            for g in r["gpus"]] == [(0, 2, "0000:05:00.0", "card1", 0, True),
                                    (1, 3, "0000:15:00.0", "card3", 0, False),
                                    (2, 4, "0000:85:00.0", "card2", 1, True)]
    assert r["nodes"] == {"0": "0-63,128-191", "1": "64-127,192-255"}
    assert (r["numa_balancing"], r["zone_reclaim_mode"], r["hip_visible_devices"]) == (0, 0, "0,1,2")


def test_procs_pages_affinity_and_threads() -> None:
    r = numa_placement.procs(PROC, SYS, cmdline_regex="tokenspeed::scheduler")
    p0, p4 = r["processes"]
    assert (p0["pid"], p0["pgid"], p0["cpu_node"], p0["pages"]) == (2597639, 2597000, 0,
                                                                    {"0": 53647342, "1": 853260})
    assert p0["local_page_share"] == round(53647342 / (53647342 + 853260), 6) == 0.984344
    assert p0["threads"] == [
        {"cpulist": "0-63,128-191", "threads": 3, "nodes": [0], "names": {"tokenspeed::sch": 1, "ts-forward": 1,
                                                                          "ts-mesh-1": 1}},
        {"cpulist": "0-255", "threads": 2, "nodes": [0, 1], "names": {"tokenspeed::sch": 2}}]
    # a 2 MiB-page mapping counts 24 pages but 24 x 2 MiB
    assert p4["cpu_node"] == 1 and p4["pages"] == {"0": 447377, "1": 54049753}
    assert p4["bytes"]["1"] == 54049729 * 4096 + 24 * 2048 * 1024


def test_selection_by_pid_pgid_and_regex() -> None:
    sel = lambda **k: numa_placement.select(PROC, **k)
    assert sel(cmdline_regex="tokenspeed::scheduler") == [2597639, 2597986]
    assert sel(pgids={2597000}) == [2597639, 2597986]
    assert sel(pgids={2597000}, cmdline_regex="dp4") == [2597986]
    assert sel(pids={4242}) == [4242]
    assert sel() == []


def test_cli_markdown_json_and_no_match() -> None:
    tool = [sys.executable, str(HERE / "numa_placement.py")]
    out = subprocess.run(tool + ["procs", "--sys-root", SYS, "--proc-root", PROC, "--pgid", "2597000"],
                         capture_output=True, text=True, check=True).stdout
    assert "| 2597639 | 2597000 | tokenspeed::sch | 0-63,128-191 | 0 | 53,647,342 | 853,260 | 0.984344 |" in out
    j = json.loads(subprocess.run(tool + ["gpus", "--sys-root", SYS, "--proc-root", PROC, "--json"],
                                  capture_output=True, text=True, check=True).stdout)
    assert [g["pci"] for g in j["gpus"]] == ["0000:05:00.0", "0000:15:00.0", "0000:85:00.0"]
    none = subprocess.run(tool + ["procs", "--sys-root", SYS, "--proc-root", PROC, "--pid", "1"],
                          capture_output=True, text=True)
    assert none.returncode == 1 and "no process matched" in none.stderr
    bare = subprocess.run(tool + ["procs", "--proc-root", PROC], capture_output=True, text=True)
    assert bare.returncode == 2 and "--cmdline-regex" in bare.stderr


# host-sample and host-window (board/gpu-job.sh GPU_JOB_HOST_CPU_EVERY_S) on a fake /proc built per test: a job tree
# (root 100 -> rank dp0 200 with two threads, rank dp1 300 with one) and two other processes (400 busy, 500 idle),
# the host nodes of fixtures/numa/sys (0: 0-63,128-191; 1: 64-127,192-255), CPUs 0 and 64 in /proc/stat.
# fixtures/numa/host-cpu-format1.jsonl is the same three samples as format 1 wrote them (the toolkit at fdd727b7, the
# sampler r1-hours' hours of dsv41-mi355-dep8-token-time ran: 8c6bdf33), so host-window reads both formats alike.

JOB_ENV = "GPU_JOB_HOST_CPU_JOB=tok-1"


def _stat_line(pid, comm, ppid, ticks, start, cpu):
    rest = ["S", ppid, ppid, 0, 0, 0, 0, 0, 0, 0, 0, ticks, 0, 0, 0, 20, 0, 1, 0, start] + [0] * 16 + [cpu]
    return f"{pid} ({comm}) " + " ".join(str(x) for x in rest) + "\n"


def _fake_proc(root, cpu_ticks, procs):
    """procs: {pid: (comm, ppid, cmdline, {tid: (comm, ticks, cpu, Cpus_allowed_list)}[, environ dict])}; a
    process's ticks are its threads' sum."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "stat").write_text("cpu  {0} 0 0 {1} 0 0 0 0 0 0\ncpu0 {0} 0 0 0 0 0 0 0 0 0\ncpu64 0 0 0 {1} 0 0 0 0 0 0\n"
                               .format(*cpu_ticks))
    (root / "loadavg").write_text("1.00 2.00 3.00 2/900 999\n")
    for pid, (comm, ppid, cmd, threads, *env) in procs.items():
        d = root / str(pid)
        (d / "task").mkdir(parents=True, exist_ok=True)
        (d / "stat").write_text(_stat_line(pid, comm, ppid, sum(t[1] for t in threads.values()), 7, 0))
        (d / "cmdline").write_text(cmd.replace(" ", "\0") + "\0")
        (d / "environ").write_text("".join(f"{k}={v}\0" for k, v in (env[0] if env else {"PATH": "/bin"}).items()))
        for tid, (tcomm, ticks, cpu, allowed) in threads.items():
            (d / "task" / str(tid)).mkdir(exist_ok=True)
            (d / "task" / str(tid) / "stat").write_text(_stat_line(tid, tcomm, ppid, ticks, 7 + tid, cpu))
            (d / "task" / str(tid) / "status").write_text(f"Name:\t{tcomm}\nCpus_allowed_list:\t{allowed}\n")


def _job(dp0_main, dp0_fwd, dp0_fwd_cpu, other):
    n0, n1 = "0-63,128-191", "64-127,192-255"
    return {100: ("bash", 1, "bash -c serve", {100: ("bash", 0, 0, "0-255")}),
            200: ("tokenspeed::sch", 100, "tokenspeed::scheduler_dp0_tp0",
                  {200: ("tokenspeed::sch", dp0_main, 0, n0), 201: ("ts-forward", dp0_fwd, dp0_fwd_cpu, "0-255")}),
            300: ("tokenspeed::sch", 100, "tokenspeed::scheduler_dp1_tp0", {300: ("tokenspeed::sch", 50, 64, n1)}),
            400: ("python3", 1, "python3 other.py", {400: ("python3", other, 64, "0-255")}),
            500: ("sshd", 1, "sshd", {500: ("sshd", 3, 0, "0-255")})}


def _samples(tmp_path, job_env=None):
    """(header, every line in written order, the sample lines) of three samples 10 s apart."""
    proc = tmp_path / "proc"
    s = numa_placement.HostSampler(100, str(proc), SYS, top=1, clk_tck=100, self_pid=999999, job_env=job_env)
    lines, out = [], []
    # (dp0 main, dp0 forward, its CPU, other) ticks: 10 s apart, dp0's forward thread moves node 0 -> 1 -> 1
    steps = [((1000, 9000), (100, 100, 0, 1000)), ((3000, 10000), (300, 600, 70, 1400)),
             ((5000, 11000), (400, 1100, 64, 1400))]
    for i, (cpu_ticks, job) in enumerate(steps):
        _fake_proc(proc, cpu_ticks, _job(*job))
        out.append(s.sample(now_utc=f"2026-12-16T19:00:{10 * i:02d}.000000Z", mono=10.0 * i))
        assert out[-1]["self_cpu_s"] >= 0
        out[-1]["self_cpu_s"] = 0.0  # measured (os.times, 10 ms steps, now and then 0.01): host-window subtracts it
        lines += s.drain() + [out[-1]]
    head = s.header(SYS, environ={"HIP_VISIBLE_DEVICES": "2,0"})
    return head, [head] + lines, out


def test_host_sample_splits_job_tree_from_other_processes(tmp_path) -> None:
    head, lines, (s0, s1, s2) = _samples(tmp_path)
    assert head["format"] == 2 and all(r["format"] == 2 for r in (s0, s1, s2))
    assert s0["dt"] is None and s0["others"]["cpu_s"] is None and s0["job"]["cpu_s"] is None
    assert [p[0] for p in s1["job"]["procs"]] == [100, 200, 300]
    assert s1["others"] == {"n": 2, "cpu_s": 4.0, "top": [[400, 4.0]], "rest_n": 0, "rest_cpu_s": 0}
    # the table: every process once, full argv, the job's claim at first sight; each job thread's name once
    procs = {r["pid"]: r for r in lines if r["kind"] == "proc"}
    assert len([r for r in lines if r["kind"] == "proc"]) == 5 and procs[400]["argv"] == ["python3", "other.py"]
    assert [procs[p]["job"] for p in (100, 200, 300, 400, 500)] == ["root", "tree", "tree", None, None]
    assert (procs[200]["start"], procs[200]["ppid"], procs[200]["comm"]) == (7, 100, "tokenspeed::sch")
    threads = [(r["pid"], r["tid"], r["comm"]) for r in lines if r["kind"] == "thread"]
    assert threads == [(100, 100, "bash"), (200, 200, "tokenspeed::sch"), (200, 201, "ts-forward"),
                       (300, 300, "tokenspeed::sch")]
    aff = [r["cpus"] for r in lines if r["kind"] == "aff"]
    assert aff == ["0-255", "0-63,128-191", "64-127,192-255"]
    # the first sample writes every thread (a baseline); later ones only a thread that ran or moved
    assert sum(len(p[2]) for p in s0["job"]["procs"]) == 4
    dp0 = s1["job"]["procs"][1]
    assert dp0[:2] == [200, 7.0] and dp0[2] == [[200, 1, 0, 0, 2.0], [201, 0, 70, 1, 5.0]]
    assert s1["job"]["procs"][0] == [100, 0.0, []] and s1["job"]["procs"][2] == [300, 0.0, []]
    assert s1["cpu"][0] == 3000 and s1["node_cpu"] == {"0": [3000, 0, 0, 0, 0, 0, 0, 0],
                                                       "1": [0, 0, 0, 10000, 0, 0, 0, 0]}
    assert s2["others"]["cpu_s"] == 0 and s2["others"]["top"] == []
    assert head["visible_devices"] == "2,0" and [g["ordinal"] for g in head["gpus"]] == [0, 1, 2]
    assert head["job_env"] is None and s1["self_cpu_s"] >= 0


def test_host_sample_new_and_exited_processes(tmp_path) -> None:
    proc = tmp_path / "proc"
    s = numa_placement.HostSampler(100, str(proc), SYS, clk_tck=100, self_pid=999999)
    _fake_proc(proc, (0, 0), _job(100, 100, 0, 1000))
    s.sample(now_utc="2026-12-16T19:00:00Z", mono=0.0)
    s.drain()
    import shutil
    shutil.rmtree(proc / "400")  # exits
    shutil.rmtree(proc / "200" / "task" / "201")  # a thread exits
    _fake_proc(proc, (0, 0), {600: ("late", 200, "late child", {600: ("late", 30, 64, "0-255")})})  # appears
    r = s.sample(now_utc="2026-12-16T19:00:05Z", mono=5.0)
    table = s.drain()
    assert r["others"]["n"] == 1 and r["others"]["cpu_s"] == 0
    late = [p for p in r["job"]["procs"] if p[0] == 600]
    assert late and late[0][1] == 0.3 and late[0][2] == [[600, 0, 64, 1, 0.3]]  # a new process counts all its time
    assert [p for p in r["job"]["procs"] if p[0] == 200][0][3:] == [[201]]  # the exited thread, by tid
    assert [(t["kind"], t["pid"]) for t in table] == [("proc", 600), ("thread", 600)]
    assert table[0]["argv"] == ["late", "child"] and table[0]["job"] == "tree"


def test_host_sample_job_by_environment_and_reparented(tmp_path) -> None:
    """JOB_RULE: a detached process carrying the job's token (the admission sampler: its own session, parent gone,
    reparented to 1) and its children are the job's; another job's token is not; a process seen in the tree stays the
    job's once reparented."""
    proc = tmp_path / "proc"
    s = numa_placement.HostSampler(100, str(proc), SYS, clk_tck=100, self_pid=999999, job_env=JOB_ENV)
    procs = _job(100, 100, 0, 1000)
    procs[700] = ("python3", 1, "/usr/bin/python3 gpu_admission.py window run", {700: ("python3", 10, 0, "0-255")},
                  {"GPU_JOB_HOST_CPU_JOB": "outer-0,tok-1"})
    procs[710] = ("sleep", 700, "sleep 1", {710: ("sleep", 1, 0, "0-255")}, {})
    procs[720] = ("python3", 1, "python3 theirs.py", {720: ("python3", 10, 0, "0-255")},
                  {"GPU_JOB_HOST_CPU_JOB": "tok-10"})
    procs[730] = ("aiperf", 200, "aiperf worker", {730: ("aiperf", 10, 0, "0-255")}, {})
    _fake_proc(proc, (0, 0), procs)
    s.sample(now_utc="2026-12-16T19:00:00Z", mono=0.0)
    table = {r["pid"]: r for r in s.drain() if r["kind"] == "proc"}
    assert [table[p]["job"] for p in (700, 710, 720, 730)] == ["env", "tree", None, "tree"]
    procs[730] = ("aiperf", 1, "aiperf worker", {730: ("aiperf", 60, 0, "0-255")}, {})  # its parent gone: reparented
    procs[700] = procs[700][:3] + ({700: ("python3", 60, 0, "0-255")},) + procs[700][4:]
    procs[720] = procs[720][:3] + ({720: ("python3", 210, 0, "0-255")},) + procs[720][4:]
    _fake_proc(proc, (0, 0), procs)
    r = s.sample(now_utc="2026-12-16T19:00:05Z", mono=5.0)
    job = {p[0]: p[1] for p in r["job"]["procs"]}
    assert set(job) == {100, 200, 300, 700, 710, 730} and (job[700], job[730]) == (0.5, 0.5)
    assert r["others"]["top"] == [[720, 2.0]] and r["others"]["n"] == 3
    assert s.header(SYS, environ={})["job_env"] == JOB_ENV
    try:
        numa_placement.HostSampler(100, str(proc), SYS, job_env="NAME")
    except ValueError as e:
        assert "NAME=TOKEN" in str(e)
    else:
        raise AssertionError("--job-env without a token accepted")


def _check_window(rec):
    r = numa_placement.host_window(str(rec), "2026-12-16T19:00:00Z", "2026-12-16T19:00:20Z")
    assert (r["samples"], r["seconds"], r["cpus"]) == (2, 20.0, 256)
    # host busy: 20 s then 20 s of jiffies over 10 s -> 2 cores; job 2+5+0 and 1+5 s; others 2 - job
    assert r["host_busy_cores"] == {"mean": 2.0, "p90": 2.0, "max": 2.0}
    assert r["job_busy_cores"] == {"mean": 0.65, "p90": 0.7, "max": 0.7}
    assert r["other_busy_cores"] == {"mean": 1.35, "p90": 1.4, "max": 1.4}
    assert r["other_visible_busy_cores"] == {"mean": 0.2, "p90": 0.4, "max": 0.4}
    assert r["top_others"][0]["comm"] == "python3" and r["top_others"][0]["cpu_s"] == 4.0
    assert r["top_others"][0]["cmd"] == "python3 other.py" and r["top_others"][0]["pids"] == [400]
    dp0, dp1 = r["ranks"]
    # rank 0 takes visible GPU 2 (node 1 in the fixture): its main thread on node 0, its forward thread on node 1
    assert (dp0["rank"], dp0["gpu"], dp0["gpu_numa_node"], dp0["busy_thread_s"]) == (0, 2, 1, 13.0)
    assert dp0["busy_s_by_node"] == {"0": 3.0, "1": 10.0} and dp0["local_share"] == round(10 / 13, 4)
    assert dp0["cpus_ran_on"] == "0,64,70" and dp0["numa_migrations"] == 1 and dp0["threads"] == 2
    assert dp0["affinity"] == ["0-255", "0-63,128-191"]
    assert (dp1["gpu"], dp1["gpu_numa_node"], dp1["busy_thread_s"], dp1["local_share"]) == (0, 0, 0.0, None)
    assert dp1["threads"] == 1 and dp1["affinity"] == ["64-127,192-255"]
    assert [(g["gpu"], g["ranks"]) for g in r["gpus"]] == [(0, [1]), (2, [0])]
    tool = [sys.executable, str(HERE / "numa_placement.py")]
    out = subprocess.run(tool + ["host-window", str(rec), "--window", "2026-12-16T19:00:00Z", "2026-12-16T19:00:20Z"],
                         capture_output=True, text=True, check=True).stdout
    assert "| other processes (host minus job) | 1.35 / 1.4 / 1.4 |" in out
    empty = subprocess.run(tool + ["host-window", str(rec), "--window", "2026-12-17T00:00:00Z", "2026-12-17T01:00:00Z"],
                           capture_output=True, text=True)
    assert empty.returncode == 1 and "no sample in the window" in empty.stderr
    return out


def test_host_window_loads_and_placement(tmp_path) -> None:
    head, lines, _ = _samples(tmp_path)
    rec = tmp_path / "rec"
    rec.mkdir()
    (rec / "host-cpu.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines) + '{"kind": "sam')
    _check_window(rec)


def test_host_window_threads(tmp_path) -> None:
    """--threads N: the job's threads by CPU seconds over the window (THREADS_RULE): rank dp0's forward thread ran
    5 s in each 10 s interval, its main thread 2 s then 1 s, the others none."""
    head, lines, _ = _samples(tmp_path)
    rec = tmp_path / "rec"
    rec.mkdir()
    (rec / "host-cpu.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    r = numa_placement.host_window(str(rec), "2026-12-16T19:00:00Z", "2026-12-16T19:00:20Z", threads_top=5)
    t = r["threads"]
    assert [(x["pid"], x["tid"], x["thread"], x["cpu_s"], x["cores_mean"]) for x in t["top"]] == [
        (200, 201, "ts-forward", 10.0, 0.5), (200, 200, "tokenspeed::sch", 3.0, 0.15)]
    assert [(x["comm"], x["thread"], x["threads"], x["cpu_s"], x["busiest_thread_cores"]) for x in t["by_name"]] == [
        ("tokenspeed::sch", "ts-forward", 1, 10.0, 0.5), ("tokenspeed::sch", "tokenspeed::sch", 1, 3.0, 0.15)]
    assert "threads" not in numa_placement.host_window(str(rec), "2026-12-16T19:00:00Z", "2026-12-16T19:00:20Z")
    out = subprocess.run([sys.executable, str(HERE / "numa_placement.py"), "host-window", str(rec), "--window",
                          "2026-12-16T19:00:00Z", "2026-12-16T19:00:20Z", "--threads", "2"],
                         capture_output=True, text=True, check=True).stdout
    assert "| 200 | tokenspeed::sch | 201 | ts-forward | 10.0 | 0.5 |" in out
    assert "| tokenspeed::sch | ts-forward | 1 | 10.0 | 0.5 | 0.5 |" in out


def test_host_window_reads_a_kept_points_gzipped_record(tmp_path) -> None:
    """serving/keep_point.sh keeps a lease's host-cpu.jsonl as lease/host-cpu.jsonl.gz (r3-late: the traced start's
    host placement was lost with the cache): host-window reads that directory and the .gz file itself as it reads
    the plain record (the same Markdown but the sampler's own CPU time, the first line, which each run measures)."""
    import gzip
    head, lines, _ = _samples(tmp_path)
    plain = tmp_path / "rec"
    plain.mkdir()
    text = "".join(json.dumps(x) + "\n" for x in lines) + '{"kind": "sam'
    (plain / "host-cpu.jsonl").write_text(text)
    kept = tmp_path / "point" / "lease"
    kept.mkdir(parents=True)
    with gzip.open(kept / "host-cpu.jsonl.gz", "wt") as f:
        f.write(text)
    want = _check_window(plain).splitlines()[1:]
    assert _check_window(kept).splitlines()[1:] == want
    assert _check_window(kept / "host-cpu.jsonl.gz").splitlines()[1:] == want
    assert numa_placement.load_host_record(str(kept)) == numa_placement.load_host_record(str(plain))


def test_host_window_reads_format_1(tmp_path) -> None:
    """A format 1 record (toolkit 6034db88 through fdd727b7, as r1-hours recorded): the same window, the same
    numbers and the same Markdown as format 2's record of the same samples (but the sampler's own CPU time, the
    first line, which this run measures)."""
    old = _check_window(TREE / "host-cpu-format1.jsonl")
    assert old.splitlines()[0].endswith("; sampler 0.0 CPU s per sample")
    head, lines, _ = _samples(tmp_path)
    rec = tmp_path / "host-cpu.jsonl"
    rec.write_text("".join(json.dumps(x) + "\n" for x in lines))
    assert _check_window(rec).splitlines()[1:] == old.splitlines()[1:]


def test_host_sample_rereads_a_renamed_process(tmp_path) -> None:
    """A process that sets its title after the sampler first saw it (vLLM's setproctitle: comm and cmdline change)
    gets a new format 2 proc line read anew, in the job's or not, so host-window sees its new command line from that
    sample on; a process that keeps its comm gets no second line."""
    proc = tmp_path / "proc"
    s = numa_placement.HostSampler(100, str(proc), SYS, clk_tck=100, self_pid=999999)
    job = {100: ("bash", 1, "bash -c serve", {100: ("bash", 0, 0, "0-255")}),
           200: ("python3", 100, "python3 -c spawn_main", {200: ("python3", 10, 0, "0-255")}),
           400: ("python3", 1, "python3 other.py", {400: ("python3", 5, 0, "0-255")})}
    lines = []
    for i in range(3):
        if i == 1:
            job[200] = ("VLLM::Worker_DP", 100, "VLLM::Worker_DP3_EP3", {200: ("VLLM::Worker_DP", 20, 0, "0-255")})
            job[400] = ("renamed", 1, "renamed --title", {400: ("renamed", 9, 0, "0-255")})
        _fake_proc(proc, (0, 0), job)
        rec = s.sample(now_utc=f"2026-12-16T19:00:{5 * i:02d}Z", mono=5.0 * i)
        table = s.drain()
        lines += table + [rec]
        procs = [(r["pid"], r["comm"], r["argv"], r["job"]) for r in table if r["kind"] == "proc"]
        if i == 0:
            assert procs == [(100, "bash", ["bash", "-c", "serve"], "root"),
                             (200, "python3", ["python3", "-c", "spawn_main"], "tree"),
                             (400, "python3", ["python3", "other.py"], None)]
        elif i == 1:
            assert procs == [(200, "VLLM::Worker_DP", ["VLLM::Worker_DP3_EP3"], "tree"),
                             (400, "renamed", ["renamed", "--title"], None)]
        else:
            assert procs == []
    rec = tmp_path / "host-cpu.jsonl"
    rec.write_text("".join(json.dumps(x) + "\n" for x in [s.header(SYS, environ={})] + lines))
    _, samples = numa_placement.load_host_record(str(rec))
    assert [[p["cmd"] for p in x["job"]["procs"] if p["pid"] == 200] for x in samples] == [
        ["python3 -c spawn_main"], ["VLLM::Worker_DP3_EP3"], ["VLLM::Worker_DP3_EP3"]]
    assert [t[3] for t in samples[1]["others"]["top"] if t[0] == 400] == ["renamed --title"]


def test_host_window_ranks_by_pid_and_vllm_anchors(tmp_path) -> None:
    """--rank-pid / --vllm-anchors name the rank processes by ID (RANK_PID_RULE); --rank-parents adds each one's
    parent. In the fixture tree, 200 (dp0's) and 300 (dp1's) have parent 100."""
    head, lines, _ = _samples(tmp_path)
    rec = tmp_path / "rec"
    rec.mkdir()
    (rec / "host-cpu.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    w = ("2026-12-16T19:00:00Z", "2026-12-16T19:00:20Z")
    by_regex = numa_placement.host_window(str(rec), *w)
    # the same ranks named by process ID, swapped: 300 is rank 0, 200 rank 1
    r = numa_placement.host_window(str(rec), *w, rank_regex="nothing", rank_pids={300: 0, 200: 1})
    assert [(k["rank"], k["pids"], k["busy_thread_s"]) for k in r["ranks"]] == [(0, [300], 0.0), (1, [200], 13.0)]
    assert r["rank_by"]["pids"] == {"200": 1, "300": 0} and by_regex["rank_by"] == {"regex": r"(?i)_dp(\d+)"}
    with_parent = numa_placement.host_window(str(rec), *w, rank_pids={200: 1}, rank_parents=True)
    assert [(k["rank"], k["pids"]) for k in with_parent["ranks"]] == [(1, [100, 200])]
    log = tmp_path / "server.stdout.log"
    log.write_text("noise\nvllm-step-anchor dp=1 wall=1797471312.422101 sync_us=80 pid=200\n"
                   "(Worker pid=3) vllm-step-anchor dp=0 wall=1797471312.4 sync_us=82 pid=300\n")
    assert numa_placement.vllm_anchor_pids(str(log)) == {200: 1, 300: 0}
    tool = [sys.executable, str(HERE / "numa_placement.py"), "host-window", str(rec), "--window", *w]
    out = json.loads(subprocess.run(tool + ["--vllm-anchors", str(log), "--json"], capture_output=True, text=True,
                                    check=True).stdout)
    assert [(k["rank"], k["pids"]) for k in out["ranks"]] == [(0, [300]), (1, [200])]
    out = json.loads(subprocess.run(tool + ["--rank-pid", "4=200", "--json"], capture_output=True, text=True,
                                    check=True).stdout)
    assert [k["rank"] for k in out["ranks"]] == [4]
    bad = subprocess.run(tool + ["--rank-pid", "x=200"], capture_output=True, text=True)
    assert bad.returncode == 2 and "expected N=PID" in bad.stderr
    bad = subprocess.run(tool + ["--rank-parents"], capture_output=True, text=True)
    assert bad.returncode == 2 and "--rank-parents needs" in bad.stderr


def test_host_window_of_a_requeued_lease_reads_its_own_header(tmp_path) -> None:
    """HEADERS_RULE (r1-tk-lease): board/leased-job.sh queued again with the same record dir appends a second
    sampler's header and samples to host-cpu.jsonl. A window in the second lease maps ranks to GPUs by the second
    header's visible devices (here 0,2 against the first's 2,0); a window over both leases pairs no samples of
    different samplers; the first lease's window reads as the record of that lease alone."""
    head, lines, _ = _samples(tmp_path)
    second = []
    for r in [dict(head, visible_devices="0,2")] + lines[1:]:
        r = json.loads(json.dumps(r))
        if r["kind"] in ("header", "sample"):
            r["utc"] = r["utc"].replace("T19:00:", "T19:01:")
        second.append(r)
    alone = tmp_path / "alone"
    alone.mkdir()
    (alone / "host-cpu.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    rec = tmp_path / "rec"
    rec.mkdir()
    (rec / "host-cpu.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines + second))
    a = ("2026-12-16T19:00:00Z", "2026-12-16T19:00:20Z")
    b = ("2026-12-16T19:01:00Z", "2026-12-16T19:01:20Z")
    first = numa_placement.host_window(str(rec), *a)
    assert {k: v for k, v in first.items() if k != "record"} == \
        {k: v for k, v in numa_placement.host_window(str(alone), *a).items() if k != "record"}
    assert [(k["rank"], k["gpu"]) for k in first["ranks"]] == [(0, 2), (1, 0)]
    later = numa_placement.host_window(str(rec), *b)
    assert [(k["rank"], k["gpu"]) for k in later["ranks"]] == [(0, 0), (1, 2)] and later["samples"] == 2
    both = numa_placement.host_window(str(rec), "2026-12-16T19:00:00Z", "2026-12-16T19:01:20Z")
    assert both["samples"] == 4


def test_host_window_smt(tmp_path) -> None:
    """--smt-offset N (SMT_RULE): in the second interval rank dp0's main thread (1 s, CPU 0) and its forward thread
    (5 s, CPU 64) sit on one physical core when CPU c and c + 64 are siblings; in the first (CPUs 0 and 70) they do
    not. At --smt-busy 0.5 only the forward thread is busy, and with offset 128 nothing is shared."""
    head, lines, _ = _samples(tmp_path)
    rec = tmp_path / "rec"
    rec.mkdir()
    (rec / "host-cpu.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    w = ("2026-12-16T19:00:00Z", "2026-12-16T19:00:20Z")
    m = numa_placement.host_window(str(rec), *w, smt_offset=64, smt_busy=0.1)["smt"]
    assert (m["busy_threads_mean"], m["shared_threads_mean"], m["shared_share"]) == (2.0, 1.0, 0.5)
    assert {(x["thread"], x["busy_thread_samples"], x["shared"]) for x in m["by_name"]} == {
        ("ts-forward", 2, 1), ("tokenspeed::sch", 2, 1)}
    m = numa_placement.host_window(str(rec), *w, smt_offset=64, smt_busy=0.5)["smt"]
    assert (m["busy_threads_mean"], m["shared_threads_mean"]) == (1.0, 0.0)
    assert numa_placement.host_window(str(rec), *w, smt_offset=128, smt_busy=0.1)["smt"]["shared_share"] == 0.0
    assert "smt" not in numa_placement.host_window(str(rec), *w)
    out = subprocess.run([sys.executable, str(HERE / "numa_placement.py"), "host-window", str(rec), "--window", *w,
                          "--smt-offset", "64", "--smt-busy", "0.1"], capture_output=True, text=True, check=True).stdout
    assert "on a physical core shared with another busy job thread 1.0 (share 0.5)" in out
