#!/usr/bin/env python3
"""Host NUMA placement of the GPUs and of the processes that drive them, read live from sysfs and /proc.

gpus: per GPU in HIP ordinal order (serving/gpu_admission.py gpu_id_map: ROCr enumerates KFD topology GPU nodes in
node order), its KFD node and gpu_id, its PCI address (the KFD node's domain and location_id), its DRM card, and
the PCI device's numa_node and local_cpulist (/sys/class/drm/cardN/device, matched by PCI_SLOT_NAME); per host
NUMA node its cpulist (/sys/devices/system/node/nodeN/cpulist); kernel.numa_balancing and vm.zone_reclaim_mode
(/proc/sys); and HIP_VISIBLE_DEVICES of the caller. A GPU whose local_cpulist is not its numa_node's cpulist is
flagged. Run it inside the job's lease, before or beside the server.

procs: per selected process (--pid, --pgid: every process of the group, and/or --cmdline-regex over the NUL-joined
/proc/PID/cmdline and the comm; with --pid/--pgid the regex filters them, alone it scans every process): its main
thread's Cpus_allowed_list and the host nodes it covers (cpu_node: the one node holding every allowed CPU, else
None), its resident pages per node summed from /proc/PID/numa_maps (pages, and bytes from each mapping's
kernelpagesize_kB), the share of them on cpu_node (local_page_share), and its threads grouped by Cpus_allowed_list
(threads, the nodes the list covers, and the thread names). Run it while the server serves; a TokenSpeed server's
rank processes are e.g. --cmdline-regex 'tokenspeed::scheduler' (or --pgid of the server's process group). Exit 1
when nothing matches.

host-sample (run by board/gpu-job.sh with GPU_JOB_HOST_CPU_EVERY_S=N, not by hand): every N s while --root-pid
lives, one JSON line appended to --out (the job's host-cpu.jsonl): a header line first (kind "header": clk_tck, the
host nodes' cpulists, the gpus mode's GPU rows, the job's HIP_VISIBLE_DEVICES or ROCR_VISIBLE_DEVICES, the sampler's
pid), then per sample (kind "sample"): the UTC time, dt (s since the previous sample; null on the first, a baseline),
/proc/loadavg, the /proc/stat aggregate cpu counters (jiffies) and each host node's sum of its CPUs' counters, the
processes outside the job's tree (every process except --root-pid's descendants and the sampler: their count, their
CPU seconds since the previous sample, the top --top by it with pid, user, comm, cmdline and CPU s, the rest
summed), every process of the job's tree (pid, ppid, pgid, comm, cmdline, CPU s since the previous sample) with each
thread as [tid, comm, index into the sample's "aff" affinity lists (sched_getaffinity), the CPU it last ran on
(/proc/PID/task/TID/stat field 39), that CPU's host node, CPU s since the previous sample], and the sampler's own
CPU seconds (self_cpu_s) and wall seconds (sample_s) for the sample. A process or thread new since the previous
sample counts all its CPU time; one that exits between samples is skipped (its time stays in the host counters).

host-window RECORD_DIR --window START_UTC END_UTC [--rank-regex RE] [--json]: from that record (RECORD_DIR's
host-cpu.jsonl, or the file itself) the samples whose time falls in the window: the host's busy cores (/proc/stat),
the job's, and the other processes' (host minus the job's tree and the sampler; and the visible other processes'
sum) as mean, p90 and max of the per-sample cores busy; the top other consumers by user and command (CPU s and mean
cores over the window); and per server rank (a job process whose comm or cmdline matches --rank-regex, default
"(?i)_dp(\\d+)": TokenSpeed's scheduler_dp<N>_tp0, vLLM's EngineCore_DP<N>; its group is the rank, which takes the
job's visible GPU at that index, else that ordinal) its GPU and the GPU's NUMA node (the header's gpus rows, or
--gpu-map a `gpus --json` record), its busy thread seconds, the share on that node (each thread's CPU time in a
sample booked to the node of the CPU it last ran on), the CPUs it ran on, its affinity lists and its threads'
moves between NUMA nodes from one sample to the next (migrations); and the same summed per GPU. Exit 1 when the
window holds no sample.

The gpus and procs modes print Markdown, or JSON with --json; --sys-root and --proc-root (default /sys and /proc)
read another tree, e.g. a recorded one (test_numa_placement.py reads fixtures/numa/).
"""
import argparse, collections, datetime, json, os, re, signal, sys, time
from pathlib import Path

sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "serving"))
from gpu_admission import gpu_id_map  # noqa: E402  (the one HIP ordinal -> KFD gpu_id mapping)


def _read(path, default=None):
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return default


def parse_cpulist(text):
    """'0-63,128-191' -> {0, ..., 63, 128, ..., 191}; '' or None -> empty set."""
    out = set()
    for part in (text or "").split(","):
        part = part.strip()
        if not part:
            continue
        lo, _, hi = part.partition("-")
        out.update(range(int(lo), int(hi or lo) + 1))
    return out


def host_nodes(sys_root):
    """{node: cpulist text} of /sys/devices/system/node/node*/cpulist."""
    root = Path(sys_root) / "devices/system/node"
    out = {}
    for d in sorted(root.glob("node[0-9]*"), key=lambda p: int(p.name[4:])) if root.is_dir() else []:
        out[int(d.name[4:])] = _read(d / "cpulist", "")
    return out


def nodes_of(cpus, nodes):
    """The host nodes whose CPUs meet the set cpus, ascending."""
    return [n for n, text in nodes.items() if cpus & parse_cpulist(text)]


def _properties(path):
    props = {}
    for line in (_read(path, "") or "").splitlines():
        k, sep, v = line.partition(" ")
        if sep:
            props[k] = v.strip()
    return props


def pci_address(domain, location_id):
    """KFD topology domain and location_id (bus << 8 | device << 3 | function) -> '0000:05:00.0'."""
    loc = int(location_id)
    return f"{int(domain):04x}:{loc >> 8 & 0xff:02x}:{loc >> 3 & 0x1f:02x}.{loc & 7:x}"


def drm_cards(sys_root):
    """{PCI address: {card, numa_node, local_cpulist, vendor}} of /sys/class/drm/card<N>/device."""
    out = {}
    root = Path(sys_root) / "class/drm"
    for card in sorted(root.iterdir()) if root.is_dir() else []:
        if not re.fullmatch(r"card\d+", card.name):
            continue
        dev = card / "device"
        slot = None
        for line in (_read(dev / "uevent", "") or "").splitlines():
            if line.startswith("PCI_SLOT_NAME="):
                slot = line.split("=", 1)[1].strip()
        slot = slot or os.path.basename(os.path.realpath(dev))
        node = _read(dev / "numa_node")
        out[slot] = {"card": card.name, "numa_node": int(node) if node not in (None, "") else None,
                     "local_cpulist": _read(dev / "local_cpulist"), "vendor": _read(dev / "vendor")}
    return out


def gpus(sys_root="/sys", proc_root="/proc", environ=None):
    """The gpus mode's record (module docstring)."""
    environ = os.environ if environ is None else environ
    topo = Path(sys_root) / "class/kfd/kfd/topology/nodes"
    kfd = {}
    for d in topo.iterdir() if topo.is_dir() else []:
        if d.name.isdigit():
            gid = _read(d / "gpu_id")
            if gid not in (None, "", "0"):
                kfd[int(gid)] = (int(d.name), _properties(d / "properties"))
    nodes = host_nodes(sys_root)
    cards = drm_cards(sys_root)
    rows = []
    for ordinal, gid in sorted(gpu_id_map(topo, len(kfd)).items()) if kfd else []:
        node, props = kfd[gid]
        pci = pci_address(props.get("domain", 0), props["location_id"])
        card = cards.get(pci, {})
        numa, local = card.get("numa_node"), card.get("local_cpulist")
        rows.append({"ordinal": ordinal, "kfd_node": node, "gpu_id": gid, "pci": pci, "card": card.get("card"),
                     "numa_node": numa, "local_cpulist": local,
                     "local_cpulist_is_node": (None if numa is None or numa not in nodes or local is None
                                               else parse_cpulist(local) == parse_cpulist(nodes[numa]))})
    sysctl = lambda p: (lambda v: int(v) if v not in (None, "") else None)(_read(Path(proc_root) / p))
    return {"gpus": rows, "nodes": {str(n): c for n, c in nodes.items()},
            "numa_balancing": sysctl("sys/kernel/numa_balancing"),
            "zone_reclaim_mode": sysctl("sys/vm/zone_reclaim_mode"),
            "hip_visible_devices": environ.get("HIP_VISIBLE_DEVICES")}


def _status(path):
    out = {}
    for line in (_read(path, "") or "").splitlines():
        k, sep, v = line.partition(":")
        if sep:
            out[k] = v.strip()
    return out


def _pgid(proc_dir):
    stat = _read(proc_dir / "stat", "") or ""
    rest = stat.rpartition(")")[2].split()
    return int(rest[2]) if len(rest) > 2 else None


def numa_map_pages(path):
    """{node: [pages, bytes]} summed over /proc/PID/numa_maps' N<node>=<pages> fields (pages of the mapping's
    kernelpagesize_kB, 4 when absent)."""
    out = collections.defaultdict(lambda: [0, 0])
    for line in (_read(path, "") or "").splitlines():
        fields = line.split()
        kb = 4
        for f in fields:
            if f.startswith("kernelpagesize_kB="):
                kb = int(f.split("=", 1)[1])
        for f in fields:
            m = re.fullmatch(r"N(\d+)=(\d+)", f)
            if m:
                out[int(m[1])][0] += int(m[2])
                out[int(m[1])][1] += int(m[2]) * kb * 1024
    return dict(sorted(out.items()))


def select(proc_root, pids=(), pgids=(), cmdline_regex=None):
    """The PIDs (ascending) the procs mode reads: --pid and the members of --pgid, filtered by the regex; with
    neither, every process whose cmdline or comm matches the regex."""
    root = Path(proc_root)
    rx = re.compile(cmdline_regex) if cmdline_regex else None
    out = []
    for d in root.iterdir():
        if not d.name.isdigit():
            continue
        pid = int(d.name)
        if pids or pgids:
            if pid not in pids and _pgid(d) not in pgids:
                continue
        elif rx is None:
            continue
        if rx is not None:
            cmd = (_read(d / "cmdline", "") or "").replace("\0", " ").strip()
            if not (rx.search(cmd) or rx.search(_read(d / "comm", "") or "")):
                continue
        out.append(pid)
    return sorted(out)


def procs(proc_root="/proc", sys_root="/sys", pids=(), pgids=(), cmdline_regex=None):
    """The procs mode's record (module docstring)."""
    nodes = host_nodes(sys_root)
    out = []
    for pid in select(proc_root, pids, pgids, cmdline_regex):
        d = Path(proc_root) / str(pid)
        st = _status(d / "status")
        allowed = st.get("Cpus_allowed_list", "")
        cpus = parse_cpulist(allowed)
        covers = nodes_of(cpus, nodes)
        cpu_node = covers[0] if len(covers) == 1 else None
        pages = numa_map_pages(d / "numa_maps")
        total = sum(v[0] for v in pages.values())
        groups = collections.OrderedDict()
        for t in sorted((d / "task").iterdir(), key=lambda p: int(p.name)) if (d / "task").is_dir() else []:
            ts = _status(t / "status")
            g = groups.setdefault(ts.get("Cpus_allowed_list", ""), collections.Counter())
            g[ts.get("Name", "?")] += 1
        threads = [{"cpulist": k, "threads": sum(c.values()), "nodes": nodes_of(parse_cpulist(k), nodes),
                    "names": dict(c.most_common())} for k, c in groups.items()]
        threads.sort(key=lambda r: -r["threads"])
        out.append({"pid": pid, "pgid": _pgid(d), "comm": _read(d / "comm"),
                    "cmdline": (_read(d / "cmdline", "") or "").replace("\0", " ").strip()[:80],
                    "cpus_allowed_list": allowed, "cpu_nodes": covers, "cpu_node": cpu_node,
                    "pages": {str(n): v[0] for n, v in pages.items()},
                    "bytes": {str(n): v[1] for n, v in pages.items()},
                    "local_page_share": (round(pages.get(cpu_node, [0])[0] / total, 6)
                                         if cpu_node is not None and total else None),
                    "threads": threads})
    return {"nodes": {str(n): c for n, c in nodes.items()}, "processes": out}


def format_cpulist(cpus):
    """{0, 1, 2, 5} -> '0-2,5'; empty -> ''."""
    out, run = [], []
    for c in sorted(cpus):
        if run and c == run[-1] + 1:
            run.append(c)
            continue
        if run:
            out.append(f"{run[0]}-{run[-1]}" if len(run) > 1 else str(run[0]))
        run = [c]
    if run:
        out.append(f"{run[0]}-{run[-1]}" if len(run) > 1 else str(run[0]))
    return ",".join(out)


def _stat_fields(text):
    """/proc/PID/stat -> (comm, fields after the comm: [0] state (field 3), [1] ppid, [2] pgrp, [11] utime,
    [12] stime, [19] starttime, [36] processor (field 39))."""
    head, _, rest = text.rpartition(")")
    return head.partition("(")[2], rest.split()


def _read_bytes(path):
    try:
        with open(path, "rb") as f:
            return f.read().decode("utf-8", "replace")
    except OSError:
        return None


def proc_cpu_counters(proc_root):
    """(aggregate cpu jiffies list, {cpu: jiffies list}) of PROC/stat (user nice system idle iowait irq softirq
    steal; guest time is inside user)."""
    agg, per = [], {}
    for line in (_read_bytes(Path(proc_root) / "stat") or "").splitlines():
        if not line.startswith("cpu"):
            continue
        name, *vals = line.split()
        vals = [int(v) for v in vals[:8]]
        if name == "cpu":
            agg = vals
        else:
            per[int(name[3:])] = vals
    return agg, per


class HostSampler:
    """The host-sample mode's state between samples (module docstring). The paths are parameters so a test runs it
    over a fake tree; affinity is read by sched_getaffinity on the live host and from the thread's status
    Cpus_allowed_list under any other proc root."""

    def __init__(self, root_pid, proc_root="/proc", sys_root="/sys", top=50, clk_tck=None, self_pid=None):
        self.root_pid, self.proc, self.top = root_pid, Path(proc_root), top
        self.live = os.path.realpath(proc_root) == "/proc"
        self.clk = clk_tck or os.sysconf("SC_CLK_TCK")
        self.self_pid = os.getpid() if self_pid is None else self_pid
        self.nodes = host_nodes(sys_root)
        self.cpu_node = {c: n for n, text in self.nodes.items() for c in parse_cpulist(text)}
        self.prev_proc, self.prev_thread, self.cmd_cache, self.users = {}, {}, {}, {}
        self.prev_t = None
        self.prev_self = None

    def _user(self, uid):
        if uid not in self.users:
            try:
                import pwd
                self.users[uid] = pwd.getpwuid(uid).pw_name
            except (KeyError, ImportError):
                self.users[uid] = str(uid)
        return self.users[uid]

    def _cmd(self, key, pid):
        if key not in self.cmd_cache:
            self.cmd_cache[key] = ((_read_bytes(self.proc / str(pid) / "cmdline") or "").replace("\0", " ")
                                   .strip()[:120])
        return self.cmd_cache[key]

    def _affinity(self, pid, tid):
        if self.live:
            try:
                return format_cpulist(os.sched_getaffinity(tid))
            except OSError:
                return None
        return _status(self.proc / str(pid) / "task" / str(tid) / "status").get("Cpus_allowed_list")

    def sample(self, now_utc=None, mono=None):
        t0 = time.monotonic()
        c0 = os.times()
        mono = t0 if mono is None else mono
        first = self.prev_t is None
        procs = {}
        for d in os.scandir(self.proc):
            if not d.name.isdigit():
                continue
            text = _read_bytes(f"{d.path}/stat")
            if not text:
                continue
            comm, f = _stat_fields(text)
            try:
                uid = d.stat().st_uid
            except OSError:
                continue
            procs[int(d.name)] = (comm, f, uid)
        children = collections.defaultdict(list)
        for pid, (_, f, _) in procs.items():
            children[int(f[1])].append(pid)
        tree, stack = set(), [self.root_pid] if self.root_pid in procs else []
        while stack:
            p = stack.pop()
            if p not in tree:
                tree.add(p)
                stack.extend(children.get(p, ()))
        clk = float(self.clk)
        cur_proc, others, n_others = {}, [], 0
        job = []
        cur_thread, aff_index, affs = {}, {}, []
        for pid, (comm, f, uid) in sorted(procs.items()):
            key = (pid, f[19])
            ticks = int(f[11]) + int(f[12])
            cur_proc[key] = ticks
            delta = None if first else (ticks - self.prev_proc.get(key, 0)) / clk
            if pid == self.self_pid:
                continue
            if pid not in tree:
                n_others += 1
                if delta:
                    others.append((delta, pid, uid, comm, key))
                continue
            threads = []
            task = self.proc / str(pid) / "task"
            try:
                tids = sorted(int(t.name) for t in os.scandir(task) if t.name.isdigit())
            except OSError:
                tids = []
            for tid in tids:
                ttext = _read_bytes(task / str(tid) / "stat")
                if not ttext:
                    continue
                tcomm, tf = _stat_fields(ttext)
                tkey = (tid, tf[19])
                tticks = int(tf[11]) + int(tf[12])
                cur_thread[tkey] = tticks
                cpu = int(tf[36]) if len(tf) > 36 else None
                aff = self._affinity(pid, tid)
                if aff not in aff_index:
                    aff_index[aff] = len(affs)
                    affs.append(aff)
                tdelta = None if first else round((tticks - self.prev_thread.get(tkey, 0)) / clk, 2)
                threads.append([tid, tcomm, aff_index[aff], cpu, self.cpu_node.get(cpu), tdelta])
            job.append({"pid": pid, "ppid": int(f[1]), "pgid": int(f[2]), "comm": comm, "cmd": self._cmd(key, pid),
                        "cpu_s": None if delta is None else round(delta, 2), "threads": threads})
        others.sort(key=lambda o: -o[0])
        top = [[pid, self._user(uid), comm, self._cmd(key, pid), round(dl, 2)]
               for dl, pid, uid, comm, key in others[:self.top]]
        rest = others[self.top:]
        agg, per = proc_cpu_counters(self.proc)
        node_cpu = {}
        for c, vals in per.items():
            n = self.cpu_node.get(c)
            if n is not None:
                acc = node_cpu.setdefault(str(n), [0] * len(vals))
                for i, v in enumerate(vals):
                    acc[i] += v
        now_utc = now_utc or datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        rec = {"kind": "sample", "utc": now_utc, "dt": None if first else round(mono - self.prev_t, 3),
               "loadavg": (_read_bytes(self.proc / "loadavg") or "").strip(), "cpu": agg, "node_cpu": node_cpu,
               "others": {"n": n_others, "cpu_s": None if first else round(sum(o[0] for o in others), 2),
                          "top": [] if first else top, "rest_n": 0 if first else len(rest),
                          "rest_cpu_s": 0 if first else round(sum(o[0] for o in rest), 2)},
               "job": {"n": len(job), "cpu_s": None if first else round(sum(p["cpu_s"] or 0 for p in job), 2),
                       "procs": job}, "aff": affs}
        self.prev_proc, self.prev_thread, self.prev_t = cur_proc, cur_thread, mono
        live = {k for k in self.cmd_cache if k in cur_proc}
        self.cmd_cache = {k: v for k, v in self.cmd_cache.items() if k in live}
        c1 = os.times()
        rec["self_cpu_s"] = round((c1.user - c0.user) + (c1.system - c0.system), 4)
        rec["sample_s"] = round(time.monotonic() - t0, 4)
        return rec

    def header(self, sys_root="/sys", environ=None):
        environ = os.environ if environ is None else environ
        try:
            g = gpus(sys_root, str(self.proc), environ)["gpus"]
        except Exception as e:  # noqa: BLE001  a host without KFD still gets its CPU record
            g = [{"error": repr(e)}]
        return {"kind": "header", "utc": datetime.datetime.now(datetime.timezone.utc).strftime(
                    "%Y-%m-%dT%H:%M:%S.%fZ"), "clk_tck": self.clk, "root_pid": self.root_pid,
                "sampler_pid": self.self_pid, "top": self.top, "nodes": {str(n): c for n, c in self.nodes.items()},
                "gpus": g, "visible_devices": environ.get("HIP_VISIBLE_DEVICES") or environ.get("ROCR_VISIBLE_DEVICES")}


def host_sample(root_pid, out, every, proc_root="/proc", sys_root="/sys", top=50):
    """The host-sample mode's loop: header, then a sample every `every` s while root_pid lives; ends on TERM."""
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    s = HostSampler(root_pid, proc_root, sys_root, top)
    with open(out, "a", encoding="utf-8") as f:
        f.write(json.dumps(s.header(sys_root), separators=(",", ":")) + "\n")
        f.flush()
        nxt = time.monotonic()
        while not stop:
            try:
                os.kill(root_pid, 0)
            except ProcessLookupError:
                break
            except PermissionError:
                pass
            f.write(json.dumps(s.sample(), separators=(",", ":")) + "\n")
            f.flush()
            nxt += every
            while not stop and time.monotonic() < nxt:
                time.sleep(min(0.5, max(0.0, nxt - time.monotonic())))
    return 0


def _utc(text):
    t = text.strip().replace("Z", "+00:00")
    d = datetime.datetime.fromisoformat(t)
    return d if d.tzinfo else d.replace(tzinfo=datetime.timezone.utc)


def _pct(values, q):
    v = sorted(values)
    return v[min(len(v) - 1, int(q * len(v)))] if v else None


def _stats(values):
    return {"mean": round(sum(values) / len(values), 3) if values else None,
            "p90": None if not values else round(_pct(values, 0.9), 3),
            "max": round(max(values), 3) if values else None}


def load_host_record(path):
    p = Path(path)
    p = p / "host-cpu.jsonl" if p.is_dir() else p
    header, samples = None, []
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:  # a line cut by the job's end
            continue
        if r.get("kind") == "header":
            header = header or r
        elif r.get("kind") == "sample":
            samples.append(r)
    return header or {}, samples


def host_window(record, start, end, rank_regex=r"(?i)_dp(\d+)", gpu_map=None):
    """The host-window mode's record (module docstring)."""
    header, samples = load_host_record(record)
    lo, hi = _utc(start), _utc(end)
    prev, rows = None, []
    for s in samples:  # a sample's deltas cover (previous sample, this one]: busy jiffies need the previous one
        if prev is not None and s.get("dt") and lo < _utc(s["utc"]) <= hi:
            rows.append((prev, s))
        prev = s
    clk = float(header.get("clk_tck") or 100)
    gpu_rows = (gpu_map or {}).get("gpus") if gpu_map else header.get("gpus") or []
    gpu_node = {g["ordinal"]: g.get("numa_node") for g in gpu_rows if "ordinal" in g}
    visible = [int(x) for x in (header.get("visible_devices") or "").split(",") if x.strip().isdigit()]
    busy = lambda v: sum(v) - v[3] - (v[4] if len(v) > 4 else 0)
    host_c, job_c, other_c, vis_c = [], [], [], []
    by_cmd = collections.defaultdict(float)
    rx = re.compile(rank_regex)
    ranks = {}
    last_node = {}
    for a, b in rows:
        dt = b["dt"]
        host_s = (busy(b["cpu"]) - busy(a["cpu"])) / clk
        job_s = b["job"]["cpu_s"] or 0.0
        self_s = b.get("self_cpu_s") or 0.0
        host_c.append(host_s / dt)
        job_c.append(job_s / dt)
        other_c.append(max(0.0, host_s - job_s - self_s) / dt)
        vis_c.append((b["others"]["cpu_s"] or 0.0) / dt)
        for pid, user, comm, cmd, cpu_s in b["others"]["top"]:
            by_cmd[(user, comm, cmd[:60])] += cpu_s
        by_cmd[("(rest)", "", "")] += b["others"].get("rest_cpu_s") or 0.0
        for p in a["job"]["procs"]:  # a thread's node at the window's first sample counts for its first move
            for th in p["threads"]:
                if th[4] is not None:
                    last_node.setdefault((p["pid"], th[0]), th[4])
        for p in b["job"]["procs"]:
            m = rx.search(p["comm"]) or rx.search(p["cmd"])
            if not m:
                continue
            rank = int(m.group(1))
            r = ranks.setdefault(rank, {"rank": rank, "pids": set(), "busy_s": 0.0, "by_node": collections.Counter(),
                                        "cpus": set(), "affinity": set(), "migrations": 0, "threads": set()})
            r["pids"].add(p["pid"])
            for tid, tcomm, ai, cpu, node, cpu_s in p["threads"]:
                r["threads"].add(tid)
                r["affinity"].add(b["aff"][ai] if ai is not None and ai < len(b["aff"]) else None)
                if cpu_s:
                    r["busy_s"] += cpu_s
                    r["by_node"][node] += cpu_s
                    r["cpus"].add(cpu)
                key = (p["pid"], tid)
                if node is not None and last_node.get(key) not in (None, node):
                    r["migrations"] += 1
                if node is not None:
                    last_node[key] = node
    wall = sum(b["dt"] for _, b in rows)
    top = sorted(by_cmd.items(), key=lambda kv: -kv[1])
    out_ranks = []
    per_gpu = {}
    for rank in sorted(ranks):
        r = ranks[rank]
        gpu = visible[rank] if rank < len(visible) else rank
        node = gpu_node.get(gpu)
        local = r["by_node"].get(node, 0.0) if node is not None else None
        row = {"rank": rank, "pids": sorted(r["pids"]), "gpu": gpu, "gpu_numa_node": node,
               "threads": len(r["threads"]), "busy_thread_s": round(r["busy_s"], 2),
               "busy_cores_mean": round(r["busy_s"] / wall, 3) if wall else None,
               "busy_s_by_node": {str(k): round(v, 2) for k, v in sorted(r["by_node"].items(), key=lambda kv: str(kv[0]))},
               "local_share": (round(local / r["busy_s"], 4) if local is not None and r["busy_s"] else None),
               "cpus_ran_on": format_cpulist({c for c in r["cpus"] if c is not None}),
               "affinity": sorted(a for a in r["affinity"] if a is not None),
               "numa_migrations": r["migrations"]}
        out_ranks.append(row)
        g = per_gpu.setdefault(gpu, {"gpu": gpu, "numa_node": node, "ranks": [], "busy_thread_s": 0.0, "local_s": 0.0,
                                     "numa_migrations": 0})
        g["ranks"].append(rank)
        g["busy_thread_s"] += r["busy_s"]
        g["local_s"] += local or 0.0
        g["numa_migrations"] += r["migrations"]
    gpus_out = [{"gpu": g["gpu"], "numa_node": g["numa_node"], "ranks": g["ranks"],
                 "busy_thread_s": round(g["busy_thread_s"], 2),
                 "local_share": round(g["local_s"] / g["busy_thread_s"], 4) if g["busy_thread_s"] and
                 g["numa_node"] is not None else None, "numa_migrations": g["numa_migrations"]}
                for _, g in sorted(per_gpu.items())]
    return {"record": str(record), "window": [start, end], "samples": len(rows), "seconds": round(wall, 3),
            "cpus": sum(len(parse_cpulist(c)) for c in (header.get("nodes") or {}).values()) or None,
            "host_busy_cores": _stats(host_c), "job_busy_cores": _stats(job_c),
            "other_busy_cores": _stats(other_c), "other_visible_busy_cores": _stats(vis_c),
            "sampler_cpu_s_per_sample": (round(sum(b.get("self_cpu_s") or 0 for _, b in rows) / len(rows), 4)
                                         if rows else None),
            "top_others": [{"user": u, "comm": c, "cmd": cmd, "cpu_s": round(v, 2),
                            "cores_mean": round(v / wall, 3) if wall else None}
                           for (u, c, cmd), v in top[:15] if v > 0],
            "ranks": out_ranks, "gpus": gpus_out}


def render_host_window(r):
    f = lambda s: f"{s['mean']} / {s['p90']} / {s['max']}"
    lines = [f"window {r['window'][0]} .. {r['window'][1]}: {r['samples']} samples over {r['seconds']} s, "
             f"{r['cpus']} CPUs; sampler {r['sampler_cpu_s_per_sample']} CPU s per sample", "",
             "| cores busy (mean / p90 / max) | |", "|---|---|",
             f"| host (/proc/stat) | {f(r['host_busy_cores'])} |", f"| the job's tree | {f(r['job_busy_cores'])} |",
             f"| other processes (host minus job) | {f(r['other_busy_cores'])} |",
             f"| other processes visible here | {f(r['other_visible_busy_cores'])} |", "",
             "| other: user | comm | command | CPU s | cores mean |", "|---|---|---|---|---|"]
    for t in r["top_others"]:
        lines.append(f"| {t['user']} | {t['comm']} | {t['cmd']} | {t['cpu_s']} | {t['cores_mean']} |")
    lines += ["", "| rank | GPU | GPU node | threads | busy thread s | cores | s by node | local share | CPUs ran on "
              "| affinity | NUMA moves |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k in r["ranks"]:
        lines.append(f"| {k['rank']} | {k['gpu']} | {k['gpu_numa_node']} | {k['threads']} | {k['busy_thread_s']} | "
                     f"{k['busy_cores_mean']} | {k['busy_s_by_node']} | {k['local_share']} | {k['cpus_ran_on']} | "
                     f"{'; '.join(k['affinity'])} | {k['numa_migrations']} |")
    lines += ["", "| GPU | node | ranks | busy thread s | local share | NUMA moves |", "|---|---|---|---|---|---|"]
    for g in r["gpus"]:
        lines.append(f"| {g['gpu']} | {g['numa_node']} | {g['ranks']} | {g['busy_thread_s']} | {g['local_share']} | "
                     f"{g['numa_migrations']} |")
    return "\n".join(lines)


def render_gpus(r):
    lines = ["| HIP ordinal | KFD node | gpu_id | PCI | card | numa_node | local_cpulist | is the node's |",
             "|---|---|---|---|---|---|---|---|"]
    for g in r["gpus"]:
        lines.append(f"| {g['ordinal']} | {g['kfd_node']} | {g['gpu_id']} | {g['pci']} | {g['card']} | "
                     f"{g['numa_node']} | {g['local_cpulist']} | {g['local_cpulist_is_node']} |")
    lines.append("")
    lines.append("nodes: " + "; ".join(f"node{n} {c}" for n, c in r["nodes"].items()) +
                 f" | numa_balancing {r['numa_balancing']} | zone_reclaim_mode {r['zone_reclaim_mode']} | "
                 f"HIP_VISIBLE_DEVICES {r['hip_visible_devices']}")
    return "\n".join(lines)


def render_procs(r):
    nodes = list(r["nodes"])
    lines = ["| pid | pgid | comm | Cpus_allowed_list | cpu_node | " + " | ".join(f"pages N{n}" for n in nodes) +
             " | local share | threads by CPU list |", "|---|---|---|---|---|" + "---|" * len(nodes) + "---|---|"]
    for p in r["processes"]:
        th = "; ".join(f"{t['threads']} on {t['cpulist']}" for t in p["threads"])
        lines.append(f"| {p['pid']} | {p['pgid']} | {p['comm']} | {p['cpus_allowed_list']} | {p['cpu_node']} | " +
                     " | ".join(f"{p['pages'].get(n, 0):,}" for n in nodes) +
                     f" | {p['local_page_share']} | {th} |")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="mode", required=True)
    for name in ("gpus", "procs"):
        p = sub.add_parser(name)
        p.add_argument("--sys-root", default="/sys")
        p.add_argument("--proc-root", default="/proc")
        p.add_argument("--json", action="store_true")
        if name == "procs":
            p.add_argument("--pid", type=int, action="append", default=[])
            p.add_argument("--pgid", type=int, action="append", default=[])
            p.add_argument("--cmdline-regex")
    p = sub.add_parser("host-sample")
    p.add_argument("--root-pid", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--every", type=float, required=True)
    p.add_argument("--top", type=int, default=50)
    p.add_argument("--sys-root", default="/sys")
    p.add_argument("--proc-root", default="/proc")
    p = sub.add_parser("host-window")
    p.add_argument("record")
    p.add_argument("--window", nargs=2, metavar=("START_UTC", "END_UTC"), required=True)
    p.add_argument("--rank-regex", default=r"(?i)_dp(\d+)")
    p.add_argument("--gpu-map", help="a `gpus --json` record in place of the record header's GPU rows")
    p.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    if a.mode == "host-sample":
        return host_sample(a.root_pid, a.out, a.every, a.proc_root, a.sys_root, a.top)
    if a.mode == "host-window":
        gm = json.loads(Path(a.gpu_map).read_text()) if a.gpu_map else None
        r = host_window(a.record, a.window[0], a.window[1], a.rank_regex, gm)
        print(json.dumps(r, indent=1) if a.json else render_host_window(r))
        if not r["samples"]:
            print("numa_placement: no sample in the window", file=sys.stderr)
            return 1
        return 0
    if a.mode == "gpus":
        r = gpus(a.sys_root, a.proc_root)
        print(json.dumps(r, indent=1) if a.json else render_gpus(r))
        return 0
    if not (a.pid or a.pgid or a.cmdline_regex):
        ap.error("procs needs --pid, --pgid or --cmdline-regex")
    r = procs(a.proc_root, a.sys_root, set(a.pid), set(a.pgid), a.cmdline_regex)
    print(json.dumps(r, indent=1) if a.json else render_procs(r))
    if not r["processes"]:
        print("numa_placement: no process matched", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
