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

Both modes print Markdown, or JSON with --json; --sys-root and --proc-root (default /sys and /proc) read another
tree, e.g. a recorded one (test_numa_placement.py reads fixtures/numa/).
"""
import argparse, collections, json, os, re, sys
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
    a = ap.parse_args(argv)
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
