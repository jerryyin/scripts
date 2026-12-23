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
lives, lines appended to --out (the job's host-cpu.jsonl) in FORMAT_RULE's format 2: a header line first (kind
"header": format, clk_tck, the host nodes' cpulists, the gpus mode's GPU rows, the job's HIP_VISIBLE_DEVICES or
ROCR_VISIBLE_DEVICES, the sampler's pid, --job-env), then per sample the table lines not written before (each
process once with its full argv, each job thread's name, each affinity list) and the sample (kind "sample"): the
UTC time, dt (s since the previous sample; null on the first, a baseline), /proc/loadavg, the /proc/stat aggregate
cpu counters (jiffies) and each host node's sum of its CPUs' counters, the other processes (every process but the
job's, JOB_RULE, and the sampler: their count, their CPU seconds since the previous sample, the top --top by it as
pid and CPU s, the rest summed), every process of the job (pid, CPU s since the previous sample) with the rows of
its threads that ran or moved: [tid, index into the "aff" table (sched_getaffinity), the CPU it last ran on
(/proc/PID/task/TID/stat field 39), that CPU's host node, CPU s since the previous sample], and the sampler's own
CPU seconds (self_cpu_s) and wall seconds (sample_s) for the sample. A process or thread
new since the previous sample counts all its CPU time; one that exits between samples is skipped (its time stays in
the host counters). --job-env NAME=TOKEN: board/gpu-job.sh exports NAME=TOKEN (appended to an outer job's value)
to the command and its lease poller, so a process that left the command's tree (detached and reparented) is still
the job's (JOB_RULE).

host-window RECORD_DIR --window START_UTC END_UTC [--rank-regex RE | --rank-pid N=PID... | --vllm-anchors LOG] [--threads N]
[--rank-parents] [--json]: from that record (RECORD_DIR's
host-cpu.jsonl, else its host-cpu.jsonl.gz (a kept point's lease/), or the file itself, gzipped or not; format 2, or
format 1 as toolkit 6034db88 through fdd727b7 wrote it; a re-queued lease's record, one header per lease, read by
HEADERS_RULE) the samples whose time falls in the window: the host's busy cores (/proc/stat),
the job's, and the other processes' (host minus the job and the sampler; and the visible other processes'
sum) as mean, p90 and max of the per-sample cores busy; the top other consumers by user and command (the first 60
characters; CPU s, mean cores over the window and, in --json, their pids, whose full argv a format 2 record's proc
lines hold); and per server rank (a job process whose comm or cmdline matches --rank-regex, default
"(?i)_dp(\\d+)": TokenSpeed's scheduler_dp<N>_tp0, vLLM's EngineCore_DP<N>; its group is the rank, which takes the
job's visible GPU at that index, else that ordinal) its GPU and the GPU's NUMA node (the header's gpus rows, or
--gpu-map a `gpus --json` record), its busy thread seconds, the share on that node (each thread's CPU time in a
sample booked to the node of the CPU it last ran on), the CPUs it ran on, its affinity lists and its threads'
moves between NUMA nodes from one sample to the next (migrations); and the same summed per GPU. Exit 1 when the
window holds no sample. --rank-pid N=PID (repeatable) or --vllm-anchors SERVER_LOG (a vLLM log served with
RECIPE_STEP_RECORD=on: each vllm-step-anchor line's pid as its dp rank) name the rank processes by ID in place of
the regex (RANK_PID_RULE); --rank-parents adds each one's parent (vLLM's EngineCore_DP<N>).

The gpus and procs modes print Markdown, or JSON with --json; --sys-root and --proc-root (default /sys and /proc)
read another tree, e.g. a recorded one (test_numa_placement.py reads fixtures/numa/).
"""
import argparse, collections, datetime, gzip, json, os, re, signal, sys, time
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


FORMAT = 2  # host-sample's record format (FORMAT_RULE); host-window also reads format 1, the lines without "format"
FORMAT_RULE = (
    "format 2: a header line (kind header, format 2), then per sample the table lines it needs that were not written "
    "before and the sample line. Table lines are written once: kind proc per process (pid, start time in clock ticks "
    "since boot, ppid, pgid, sid, user, comm, the full argv, and job: root, tree or env when the job claimed it at "
    "first sight, else null; again, read anew, when its comm changes: vLLM's ranks rename themselves after spawning), kind thread per job thread (pid, tid, start, comm; again when its comm changes) and kind "
    "aff per affinity list (i, cpus). A sample names processes by pid (a pid's latest proc line): others' top rows "
    "[pid, CPU s]; job processes [pid, CPU s, thread rows, gone tids (only when some exited)], a thread row "
    "[tid, aff i, last CPU, its node, CPU s] written when the thread is new, ran a tick, moved CPU or changed "
    "affinity; a live thread left out ran no tick and kept its last row. Format 1 (toolkit 6034db88 through "
    "fdd727b7) repeated each process's command (cut at 120 characters) and every thread's full row in every sample.")
JOB_RULE = (
    "the job's processes are --root-pid's descendants, every process whose environment holds --job-env NAME=TOKEN "
    "(TOKEN one of NAME's comma-separated values; read once per process), every process once booked to the job (it "
    "stays the job's while it lives, reparented or not), and all their descendants; minus the sampler. A detached "
    "process (gpu_admission.py window start's sampler: start_new_session, its parent gone, reparented to PID 1) "
    "carries the environment gpu-job.sh exported, so it is the job's, not another process")


def _job_env_match(environ_bytes, name, token):
    """True when NUL-separated ENVIRON_BYTES holds NAME=V with TOKEN one of V's comma-separated values."""
    prefix = name.encode() + b"="
    for item in (environ_bytes or b"").split(b"\0"):
        if item.startswith(prefix):
            return token.encode() in item[len(prefix):].split(b",")
    return False


class HostSampler:
    """The host-sample mode's state between samples (module docstring). The paths are parameters so a test runs it
    over a fake tree; affinity is read by sched_getaffinity on the live host and from the thread's status
    Cpus_allowed_list under any other proc root. sample() returns the sample line; drain() then returns the table
    lines (kind proc, thread, aff) the sample refers to that were not written before, to be written ahead of it."""

    def __init__(self, root_pid, proc_root="/proc", sys_root="/sys", top=50, clk_tck=None, self_pid=None,
                 job_env=None):
        self.root_pid, self.proc, self.top = root_pid, Path(proc_root), top
        self.live = os.path.realpath(proc_root) == "/proc"
        self.clk = clk_tck or os.sysconf("SC_CLK_TCK")
        self.self_pid = os.getpid() if self_pid is None else self_pid
        self.job_env = None
        if job_env:
            name, sep, token = job_env.partition("=")
            if not (name and sep and token) or "," in token:
                raise ValueError(f"--job-env takes NAME=TOKEN (a token without a comma), got {job_env!r}")
            self.job_env = (name, token)
        self.nodes = host_nodes(sys_root)
        self.cpu_node = {c: n for n, text in self.nodes.items() for c in parse_cpulist(text)}
        self.prev_proc, self.prev_thread, self.users = {}, {}, {}
        self.prev_t = None
        self.seen = {}  # (pid, starttime) -> how the job claimed it at first sight ("root", "env") or None
        self.job_keys = set()  # (pid, starttime) booked to the job once: stays the job's while it lives
        self.thread_rows = {}  # (tid, starttime) -> [aff index, cpu, comm] last written
        self.proc_comm = {}  # (pid, starttime) -> the comm of its last proc line
        self.aff_index, self.cpus_text = {}, {}
        self.pending = []

    def drain(self):
        out, self.pending = self.pending, []
        return out

    def _user(self, uid):
        if uid not in self.users:
            try:
                import pwd
                self.users[uid] = pwd.getpwuid(uid).pw_name
            except (KeyError, ImportError):
                self.users[uid] = str(uid)
        return self.users[uid]

    def _affinity(self, pid, tid):
        if self.live:
            try:
                cpus = frozenset(os.sched_getaffinity(tid))
            except OSError:
                return None
            if cpus not in self.cpus_text:  # formatting a 256-CPU set was half a sample's CPU time
                self.cpus_text[cpus] = format_cpulist(cpus)
            return self.cpus_text[cpus]
        return _status(self.proc / str(pid) / "task" / str(tid) / "status").get("Cpus_allowed_list")

    def _aff(self, text):
        if text not in self.aff_index:
            self.aff_index[text] = len(self.aff_index)
            self.pending.append({"kind": "aff", "i": self.aff_index[text], "cpus": text})
        return self.aff_index[text]

    def _claim(self, pid, in_tree):
        """How the job claims a process at first sight (JOB_RULE): "root", "env" (its environment holds --job-env) or
        None (in the job only as a descendant, or not)."""
        if pid == self.root_pid:
            return "root"
        if in_tree or not self.job_env:
            return None
        try:
            with open(self.proc / str(pid) / "environ", "rb") as fh:
                env = fh.read()
        except OSError:
            return None
        return "env" if _job_env_match(env, *self.job_env) else None

    def _proc_line(self, pid, comm, f, uid, job):
        """A process's table line, written once per (pid, start time) and again when its comm changes (a process
        that sets its title after the sampler first saw it, as vLLM's workers and engine cores do): its full argv,
        read at that time."""
        raw = _read_bytes(self.proc / str(pid) / "cmdline") or ""
        argv = raw.split("\0")
        if argv and argv[-1] == "":
            argv.pop()
        self.proc_comm[(pid, f[19])] = comm
        self.pending.append({"kind": "proc", "pid": pid, "start": int(f[19]), "ppid": int(f[1]), "pgid": int(f[2]),
                             "sid": int(f[3]), "user": self._user(uid), "comm": comm, "argv": argv, "job": job})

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

        def closure(roots):
            out, stack = set(), [p for p in roots if p in procs]
            while stack:
                p = stack.pop()
                if p not in out:
                    out.add(p)
                    stack.extend(children.get(p, ()))
            return out

        tree = closure([self.root_pid])
        roots, new = set(tree), []
        for pid, (comm, f, uid) in procs.items():
            key = (pid, f[19])
            if key not in self.seen:
                self.seen[key] = self._claim(pid, pid in tree)
                new.append(pid)
            if self.seen[key] or key in self.job_keys:
                roots.add(pid)
        job_pids = closure(roots) - {self.self_pid}
        renamed = [pid for pid, (comm, f, _) in procs.items()
                   if (pid, f[19]) in self.proc_comm and self.proc_comm[(pid, f[19])] != comm]
        for pid in new + renamed:  # a process renamed since its line (vLLM's setproctitle) gets a new line
            comm, f, uid = procs[pid]
            self._proc_line(pid, comm, f, uid, self.seen[(pid, f[19])] or ("tree" if pid in job_pids else None))
        clk = float(self.clk)
        cur_proc, others, n_others = {}, [], 0
        job, job_s = [], 0.0
        cur_thread, prev_tids = {}, collections.defaultdict(list)
        for tkey, (tpid, _) in self.prev_thread.items():
            prev_tids[tpid].append(tkey)
        for pid, (comm, f, uid) in sorted(procs.items()):
            key = (pid, f[19])
            ticks = int(f[11]) + int(f[12])
            cur_proc[key] = ticks
            delta = None if first else (ticks - self.prev_proc.get(key, 0)) / clk
            if pid == self.self_pid:
                continue
            if pid not in job_pids:
                n_others += 1
                if delta:
                    others.append((delta, pid))
                continue
            self.job_keys.add(key)
            rows = []
            task = f"{self.proc}/{pid}/task"
            try:
                tids = sorted(int(t.name) for t in os.scandir(task) if t.name.isdigit())
            except OSError:
                tids = []
            for tid in tids:
                ttext = _read_bytes(f"{task}/{tid}/stat")
                if not ttext:
                    continue
                tcomm, tf = _stat_fields(ttext)
                tkey = (tid, tf[19])
                tticks = int(tf[11]) + int(tf[12])
                cur_thread[tkey] = (pid, tticks)
                cpu = int(tf[36]) if len(tf) > 36 else None
                ai = self._aff(self._affinity(pid, tid))
                last = self.thread_rows.get(tkey)
                if last is None or last[2] != tcomm:
                    self.pending.append({"kind": "thread", "pid": pid, "tid": tid, "start": int(tf[19]), "comm": tcomm})
                prev = self.prev_thread.get(tkey)
                tdelta = None if first else round((tticks - (prev[1] if prev else 0)) / clk, 2)
                if first or prev is None or tdelta or last is None or last[0] != ai or last[1] != cpu:
                    rows.append([tid, ai, cpu, self.cpu_node.get(cpu), tdelta])
                self.thread_rows[tkey] = [ai, cpu, tcomm]
            gone = [tkey[0] for tkey in prev_tids.get(pid, ()) if tkey not in cur_thread]
            cpu_s = None if delta is None else round(delta, 2)
            job_s += cpu_s or 0.0
            job.append([pid, cpu_s, rows] + ([sorted(gone)] if gone else []))
        others.sort(key=lambda o: -o[0])
        top = [[pid, round(dl, 2)] for dl, pid in others[:self.top]]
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
        rec = {"kind": "sample", "format": FORMAT, "utc": now_utc,
               "dt": None if first else round(mono - self.prev_t, 3),
               "loadavg": (_read_bytes(self.proc / "loadavg") or "").strip(), "cpu": agg, "node_cpu": node_cpu,
               "others": {"n": n_others, "cpu_s": None if first else round(sum(o[0] for o in others), 2),
                          "top": [] if first else top, "rest_n": 0 if first else len(rest),
                          "rest_cpu_s": 0 if first else round(sum(o[0] for o in rest), 2)},
               "job": {"n": len(job), "cpu_s": None if first else round(job_s, 2), "procs": job}}
        self.prev_proc, self.prev_thread, self.prev_t = cur_proc, cur_thread, mono
        live = set(cur_proc)
        self.seen = {k: v for k, v in self.seen.items() if k in live}
        self.proc_comm = {k: v for k, v in self.proc_comm.items() if k in live}
        self.job_keys &= live
        self.thread_rows = {k: v for k, v in self.thread_rows.items() if k in cur_thread}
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
        return {"kind": "header", "format": FORMAT, "utc": datetime.datetime.now(datetime.timezone.utc).strftime(
                    "%Y-%m-%dT%H:%M:%S.%fZ"), "clk_tck": self.clk, "root_pid": self.root_pid,
                "sampler_pid": self.self_pid, "top": self.top, "job_env": "=".join(self.job_env) if self.job_env
                else None, "nodes": {str(n): c for n, c in self.nodes.items()},
                "gpus": g, "visible_devices": environ.get("HIP_VISIBLE_DEVICES") or environ.get("ROCR_VISIBLE_DEVICES")}


def host_sample(root_pid, out, every, proc_root="/proc", sys_root="/sys", top=50, job_env=None):
    """The host-sample mode's loop: header, then a sample every `every` s while root_pid lives; ends on TERM."""
    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    s = HostSampler(root_pid, proc_root, sys_root, top, job_env=job_env)
    dump = lambda r: json.dumps(r, separators=(",", ":")) + "\n"  # noqa: E731
    with open(out, "a", encoding="utf-8") as f:
        f.write(dump(s.header(sys_root)))
        f.flush()
        nxt = time.monotonic()
        while not stop:
            try:
                os.kill(root_pid, 0)
            except ProcessLookupError:
                break
            except PermissionError:
                pass
            rec = s.sample()
            f.write("".join(dump(r) for r in s.drain() + [rec]))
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


def _decode_format2(lines, sample_headers=None):
    """Format 2 lines (FORMAT_RULE) -> (header, samples in format 1's shape): each sample's others' top rows and job
    processes get their user, comm and command from the proc table and every live thread of a job process its row,
    a thread the sample left out being the one last written with 0.0 CPU s; "aff" is the record's affinity table.
    SAMPLE_HEADERS, a list, gets each sample's header (the last one before it: HEADERS_RULE)."""
    header, samples, current = None, [], None
    procs, tcomm, affs, state = {}, {}, [], {}
    for r in lines:
        kind = r.get("kind")
        if kind == "header":
            header, current = header or r, r
        elif kind == "proc":
            procs[r["pid"]] = r
        elif kind == "thread":
            tcomm[r["tid"]] = r["comm"]
        elif kind == "aff":
            while len(affs) <= r["i"]:
                affs.append(None)
            affs[r["i"]] = r["cpus"]
        elif kind == "sample":
            def info(pid):
                p = procs.get(pid) or {}
                return p, " ".join(p.get("argv") or []).strip()[:120]
            top = []
            for pid, cpu_s in r["others"]["top"]:
                p, cmd = info(pid)
                top.append([pid, p.get("user", ""), p.get("comm", ""), cmd, cpu_s])
            job, live = [], {}
            for row in r["job"]["procs"]:
                pid, cpu_s, rows = row[0], row[1], row[2]
                gone = row[3] if len(row) > 3 else []
                threads = state.get(pid, {})
                for tid in gone:
                    threads.pop(tid, None)
                for k in list(threads):  # a thread not written this sample ran no tick: its row at 0.0 CPU s
                    t = threads[k]
                    if t[5] != 0.0:
                        threads[k] = t[:5] + [0.0]
                for tid, ai, cpu, node, t_s in rows:
                    threads[tid] = [tid, tcomm.get(tid, ""), ai, cpu, node, t_s]
                live[pid] = threads
                p, cmd = info(pid)
                job.append({"pid": pid, "ppid": p.get("ppid"), "pgid": p.get("pgid"), "comm": p.get("comm", ""),
                            "cmd": cmd, "cpu_s": cpu_s, "threads": [threads[k] for k in sorted(threads)]})
            state = live
            s = dict(r, others=dict(r["others"], top=top), job=dict(r["job"], procs=job), aff=list(affs))
            samples.append(s)
            if sample_headers is not None:
                sample_headers.append(current)
    return header or {}, samples


HEADERS_RULE = (
    "a record of a re-queued lease (board/leased-job.sh queued again with the same record dir) holds one header per "
    "lease, each sampler appending its own: a sample belongs to the last header before it, host-window reads the GPUs, "
    "visible devices, nodes and clk_tck of the header of the window's first sample, and pairs no two samples of "
    "different headers (another sampler's counters)")


def load_host_record(path, sample_headers=None):
    """A host-cpu.jsonl (or its record directory) of either format -> (header, samples in format 1's shape). A
    gzipped record (host-cpu.jsonl.gz, as serving/keep_point.sh keeps it under a point's lease/) is read alike, and
    a directory without host-cpu.jsonl is read from its host-cpu.jsonl.gz. The header returned is the first;
    SAMPLE_HEADERS, a list, gets each sample's own (HEADERS_RULE)."""
    p = Path(path)
    if p.is_dir():
        p = p / "host-cpu.jsonl" if (p / "host-cpu.jsonl").exists() or not (p / "host-cpu.jsonl.gz").exists() \
            else p / "host-cpu.jsonl.gz"
    if p.suffix == ".gz":
        with gzip.open(p, "rt", encoding="utf-8") as f:
            text = f.read()
    else:
        text = p.read_text(encoding="utf-8")
    lines = []
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            lines.append(json.loads(line))
        except json.JSONDecodeError:  # a line cut by the job's end
            continue
    if any(r.get("format") == 2 or r.get("kind") in ("proc", "thread", "aff") for r in lines[:3]):
        return _decode_format2(lines, sample_headers)
    header, samples, current = None, [], None
    for r in lines:
        if r.get("kind") == "header":
            header, current = header or r, r
        elif r.get("kind") == "sample":
            samples.append(r)
            if sample_headers is not None:
                sample_headers.append(current)
    return header or {}, samples


RANK_PID_RULE = (
    "--rank-pid N=PID (repeatable) or --vllm-anchors SERVER_LOG (each vllm-step-anchor line's pid as its dp rank) names "
    "the rank processes by process ID in place of --rank-regex; --rank-parents adds each such process's parent in the "
    "sample (vLLM: the worker's EngineCore_DP<N>) to its rank; a rank takes the job's visible GPU at its index, else "
    "that ordinal, as with the regex")


def vllm_anchor_pids(path):
    """{pid: DP rank} from the vllm-step-anchor lines (dp=D ... pid=P) of a vLLM server log served with the toolkit
    recipe's RECIPE_STEP_RECORD=on (serving/recipes/vllm-step-record/sitecustomize.py): each DP engine's worker, the
    process that drives its GPU."""
    rx = re.compile(r"vllm-step-anchor dp=(\d+) wall=[\d.]+ sync_us=\d+ pid=(\d+)")
    out = {}
    with open(path, errors="replace") as fh:
        for line in fh:
            if "vllm-step-anchor" in line:
                m = rx.search(line)
                if m:
                    out[int(m.group(2))] = int(m.group(1))
    return out


def host_window(record, start, end, rank_regex=r"(?i)_dp(\d+)", gpu_map=None, rank_pids=None, rank_parents=False,
                threads_top=0, smt_offset=None, smt_busy=0.5):
    """The host-window mode's record (module docstring). RANK_PIDS ({pid: rank}) names rank processes by process ID
    in place of RANK_REGEX (RANK_PID_RULE); with RANK_PARENTS each such process's parent joins its rank. THREADS_TOP
    N > 0 adds the job's threads (THREADS_RULE)."""
    headers = []
    header, samples = load_host_record(record, headers)
    lo, hi = _utc(start), _utc(end)
    prev, rows, own = None, [], []
    for s, h in zip(samples, headers):  # a sample's deltas cover (previous sample, this one]: busy jiffies need it
        if prev is not None and s.get("dt") and prev[1] is h and lo < _utc(s["utc"]) <= hi:
            rows.append((prev[0], s))
            own.append(h)
        prev = (s, h)
    header = (own[0] if own else None) or header  # HEADERS_RULE
    clk = float(header.get("clk_tck") or 100)
    gpu_rows = (gpu_map or {}).get("gpus") if gpu_map else header.get("gpus") or []
    gpu_node = {g["ordinal"]: g.get("numa_node") for g in gpu_rows if "ordinal" in g}
    visible = [int(x) for x in (header.get("visible_devices") or "").split(",") if x.strip().isdigit()]
    busy = lambda v: sum(v) - v[3] - (v[4] if len(v) > 4 else 0)
    host_c, job_c, other_c, vis_c = [], [], [], []
    by_cmd = collections.defaultdict(float)
    by_pids = collections.defaultdict(set)
    rx = re.compile(rank_regex)
    rank_pids = dict(rank_pids or {})
    ranks = {}
    last_node = {}
    by_thread = collections.defaultdict(float)
    smt = {"samples": 0, "busy": 0, "shared": 0, "by_name": collections.defaultdict(lambda: [0, 0])}
    for a, b in rows:
        dt = b["dt"]
        if smt_offset:  # SMT_RULE
            busy_th = [(p["comm"], th[1], th[3]) for p in b["job"]["procs"] for th in p["threads"]
                       if th[5] is not None and th[3] is not None and th[5] >= smt_busy * dt]
            core = collections.Counter(c % smt_offset for _, _, c in busy_th)
            smt["samples"] += 1
            smt["busy"] += len(busy_th)
            for pc, tc, c in busy_th:
                sh = core[c % smt_offset] > 1
                smt["shared"] += sh
                x = smt["by_name"][(pc, tc)]
                x[0] += 1
                x[1] += sh
        host_s = (busy(b["cpu"]) - busy(a["cpu"])) / clk
        job_s = b["job"]["cpu_s"] or 0.0
        self_s = b.get("self_cpu_s") or 0.0
        host_c.append(host_s / dt)
        job_c.append(job_s / dt)
        other_c.append(max(0.0, host_s - job_s - self_s) / dt)
        vis_c.append((b["others"]["cpu_s"] or 0.0) / dt)
        for pid, user, comm, cmd, cpu_s in b["others"]["top"]:
            by_cmd[(user, comm, cmd[:60])] += cpu_s
            by_pids[(user, comm, cmd[:60])].add(pid)
        by_cmd[("(rest)", "", "")] += b["others"].get("rest_cpu_s") or 0.0
        for p in a["job"]["procs"]:  # a thread's node at the window's first sample counts for its first move
            for th in p["threads"]:
                if th[4] is not None:
                    last_node.setdefault((p["pid"], th[0]), th[4])
        if threads_top:
            for p in b["job"]["procs"]:
                for th in p["threads"]:
                    if th[5]:
                        by_thread[(p["pid"], p["comm"], th[0], th[1])] += th[5]
        by_pid = dict(rank_pids)
        if rank_pids and rank_parents:
            for p in b["job"]["procs"]:
                if p["pid"] in rank_pids:
                    by_pid.setdefault(p["ppid"], rank_pids[p["pid"]])
        for p in b["job"]["procs"]:
            if rank_pids:
                rank = by_pid.get(p["pid"])
                if rank is None:
                    continue
            else:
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
    threads_out = None
    if threads_top:
        names = collections.defaultdict(list)
        for (pid, pcomm, tid, tcomm), v in by_thread.items():
            names[(pcomm, tcomm)].append(v)
        threads_out = {
            "rule": THREADS_RULE,
            "top": [{"pid": pid, "comm": pcomm, "tid": tid, "thread": tcomm, "cpu_s": round(v, 2),
                     "cores_mean": round(v / wall, 3) if wall else None}
                    for (pid, pcomm, tid, tcomm), v in sorted(by_thread.items(), key=lambda kv: -kv[1])[:threads_top]],
            "by_name": [{"comm": pc, "thread": tc, "threads": len(vs), "cpu_s": round(sum(vs), 2),
                         "cores_mean": round(sum(vs) / wall, 3) if wall else None,
                         "busiest_thread_cores": round(max(vs) / wall, 3) if wall else None}
                        for (pc, tc), vs in sorted(names.items(), key=lambda kv: -sum(kv[1]))[:threads_top]]}
    smt_out = None
    if smt_offset:
        n = smt["samples"]
        smt_out = {"rule": SMT_RULE, "offset": smt_offset, "busy_share": smt_busy,
                   "busy_threads_mean": round(smt["busy"] / n, 2) if n else None,
                   "shared_threads_mean": round(smt["shared"] / n, 2) if n else None,
                   "shared_share": round(smt["shared"] / smt["busy"], 4) if smt["busy"] else None,
                   "by_name": [{"comm": pc, "thread": tc, "busy_thread_samples": v[0], "shared": v[1],
                                "shared_share": round(v[1] / v[0], 4) if v[0] else None}
                               for (pc, tc), v in sorted(smt["by_name"].items(), key=lambda kv: -kv[1][0])]}
    return {"record": str(record), "window": [start, end], "samples": len(rows), "seconds": round(wall, 3),
            "rank_by": ({"rule": RANK_PID_RULE, "pids": {str(k): v for k, v in sorted(rank_pids.items())},
                         "parents": bool(rank_parents)} if rank_pids else {"regex": rank_regex}),
            "cpus": sum(len(parse_cpulist(c)) for c in (header.get("nodes") or {}).values()) or None,
            "host_busy_cores": _stats(host_c), "job_busy_cores": _stats(job_c),
            "other_busy_cores": _stats(other_c), "other_visible_busy_cores": _stats(vis_c),
            "sampler_cpu_s_per_sample": (round(sum(b.get("self_cpu_s") or 0 for _, b in rows) / len(rows), 4)
                                         if rows else None),
            "top_others": [{"user": u, "comm": c, "cmd": cmd, "cpu_s": round(v, 2),
                            "cores_mean": round(v / wall, 3) if wall else None,
                            "pids": sorted(by_pids.get((u, c, cmd), ()))}
                           for (u, c, cmd), v in top[:15] if v > 0],
            "ranks": out_ranks, "gpus": gpus_out, **({"threads": threads_out} if threads_out else {}),
            **({"smt": smt_out} if smt_out else {})}


SMT_RULE = (
    "--smt-offset N (a host whose logical CPU c and c + N are one physical core's two threads, e.g. 128 on two "
    "64-core sockets with SMT on): in each sample, the job's busy threads (CPU s since the previous sample at least "
    "--smt-busy x the interval) by the CPU each last ran on; a busy thread is shared when another busy job thread's last "
    "CPU is on the same physical core (c mod N). Per sample the busy threads and the shared ones (means), their share, "
    "and per (process comm, thread name) the busy-thread samples and the shared share. A last-CPU snapshot, not a "
    "schedule: it estimates how often two of the job's busy threads ran as SMT siblings, which a host without SMT "
    "cannot do; other processes' threads on the sibling are not counted")


THREADS_RULE = (
    "--threads N: every job thread's CPU seconds summed over the window's samples (format 2's per-thread rows: CPU s "
    "since the previous sample; a thread the sample left out ran no tick), the top N threads with their process "
    "(pid, comm) and thread name, and the top N (process comm, thread name) pairs summed over their threads with the "
    "busiest one's cores: a single thread near 1.0 core is a serial stage (e.g. a transport's one I/O thread)")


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
    m = r.get("smt")
    if m:
        lines += ["", f"SMT (offset {m['offset']}, busy >= {m['busy_share']} of the interval): busy job threads mean "
                  f"{m['busy_threads_mean']}, on a physical core shared with another busy job thread {m['shared_threads_mean']} "
                  f"(share {m['shared_share']})", "", "| process comm | thread name | busy thread samples | shared | shared share |",
                  "|---|---|---|---|---|"]
        lines += [f"| {x['comm']} | {x['thread']} | {x['busy_thread_samples']} | {x['shared']} | {x['shared_share']} |"
                  for x in m["by_name"][:15]]
    t = r.get("threads")
    if t:
        lines += ["", "| job thread: pid | comm | tid | thread | CPU s | cores mean |", "|---|---|---|---|---|---|"]
        for x in t["top"]:
            lines.append(f"| {x['pid']} | {x['comm']} | {x['tid']} | {x['thread']} | {x['cpu_s']} | {x['cores_mean']} |")
        lines += ["", "| process comm | thread name | threads | CPU s | cores mean | busiest thread cores |",
                  "|---|---|---|---|---|---|"]
        for x in t["by_name"]:
            lines.append(f"| {x['comm']} | {x['thread']} | {x['threads']} | {x['cpu_s']} | {x['cores_mean']} | "
                         f"{x['busiest_thread_cores']} |")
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
    p.add_argument("--job-env", metavar="NAME=TOKEN",
                   help="a process whose environment holds it is the job's (JOB_RULE)")
    p = sub.add_parser("host-window")
    p.add_argument("record")
    p.add_argument("--window", nargs=2, metavar=("START_UTC", "END_UTC"), required=True)
    p.add_argument("--rank-regex", default=r"(?i)_dp(\d+)")
    p.add_argument("--gpu-map", help="a `gpus --json` record in place of the record header's GPU rows")
    p.add_argument("--rank-pid", action="append", default=[], metavar="N=PID",
                   help="rank N's process by ID (repeatable; in place of --rank-regex: RANK_PID_RULE)")
    p.add_argument("--vllm-anchors", metavar="SERVER_LOG",
                   help="the rank processes from a vLLM log's vllm-step-anchor lines (RECIPE_STEP_RECORD=on)")
    p.add_argument("--rank-parents", action="store_true",
                   help="with --rank-pid / --vllm-anchors: each rank process's parent joins its rank")
    p.add_argument("--threads", type=int, default=0, metavar="N",
                   help="also the job's top N threads and thread names by CPU seconds (THREADS_RULE)")
    p.add_argument("--smt-offset", type=int, metavar="N",
                   help="logical CPUs c and c + N are one core's SMT threads: how often the job's busy threads sat "
                        "on a shared core (SMT_RULE)")
    p.add_argument("--smt-busy", type=float, default=0.5, metavar="F",
                   help="--smt-offset: a thread is busy at F x the sample interval of CPU or more (default 0.5)")
    p.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    if a.mode == "host-sample":
        return host_sample(a.root_pid, a.out, a.every, a.proc_root, a.sys_root, a.top, a.job_env)
    if a.mode == "host-window":
        gm = json.loads(Path(a.gpu_map).read_text()) if a.gpu_map else None
        rank_pids = vllm_anchor_pids(a.vllm_anchors) if a.vllm_anchors else {}
        for kv in a.rank_pid:
            n, _, pid = kv.partition("=")
            if not (n.isdigit() and pid.isdigit()):
                ap.error(f"--rank-pid {kv}: expected N=PID")
            rank_pids[int(pid)] = int(n)
        if a.vllm_anchors and not rank_pids:
            ap.error(f"--vllm-anchors {a.vllm_anchors}: no vllm-step-anchor line")
        if a.rank_parents and not rank_pids:
            ap.error("--rank-parents needs --rank-pid or --vllm-anchors")
        if a.smt_offset is not None and a.smt_offset < 1:
            ap.error("--smt-offset N: N >= 1")
        r = host_window(a.record, a.window[0], a.window[1], a.rank_regex, gm, rank_pids, a.rank_parents, a.threads,
                        a.smt_offset, a.smt_busy)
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
