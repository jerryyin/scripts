"""CPU tests for numa_placement.py on a recorded host tree (fixtures/numa/; no GPU, no live /sys or /proc read).

The tree holds round-0011 request r11-screen's NUMA check of this campaign's MI355X host (dsv41-mi355-c64-384): host
nodes 0 (0-63,128-191) and 1 (64-127,192-255), numa_balancing 0, zone_reclaim_mode 0; three of its GPUs, KFD nodes
2-4 at PCI 05:00, 15:00 and 85:00 (location_id 1280, 5376, 34048) whose DRM cards enumerate in another order
(card1 05:00, card2 85:00, card3 15:00; card0 a BMC display without numa_node), 15:00's local_cpulist changed to
0-255 to be flagged; and two rank processes of one server group (pgid 2597000) with rank dp0's and dp4's pages per
node of r11-screen's P0 table (53,647,342 / 853,260 and 447,377 / 54,049,753), split over mappings, plus an
unrelated process. Run: cd profiling && python3 -m pytest -q -p no:cacheprovider test_numa_placement.py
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
