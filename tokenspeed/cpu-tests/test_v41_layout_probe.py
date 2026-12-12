"""Tests of v41_layout_probe.py (pytest, no GPU). The search and the stride report run on a stand-in planner;
V41_LAYOUT_TS_SRC=TREE (a TokenSpeed checkout or export with the V4.1 cache recipe) adds the run on that tree under
board/no-gpu/no-gpu-run."""
import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("v41_layout_probe", HERE / "v41_layout_probe.py")
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)

PAYLOAD = {"swa": 1000, "r2": 100, "r1": 50, "tail": 10}


class Recipe:
    prefix_granularity, alignment, max_padding_fraction = 1, 1, 0.05

    def groups(self):
        return [(SimpleNamespace(group_id=g), [SimpleNamespace(payload_bytes=b)]) for g, b in PAYLOAD.items()]

    def packing(self, groups):
        return {"swa": 1, "r2": 10, "r1": 20, "tail": 100}


def fake_pack(groups, prefix_granularity, cache_blocks_per_lcm_block, alignment, max_padding_fraction):
    """A planner stand-in: the parent is the largest plane; a pin set is refused when any group pads it by more than
    max_padding_fraction; fields carry a page stride of the group's plane."""
    planes = {g: n * PAYLOAD[g] for g, n in cache_blocks_per_lcm_block.items()}
    parent = max(planes.values())
    if any((parent - p) / parent > max_padding_fraction for p in planes.values()):
        raise ValueError("padding")
    fields = [SimpleNamespace(field_id=f, page_stride_bytes=s)
              for f, s in (("layer.0.swa", planes["swa"]), ("layer.2.global_kv", parent // cache_blocks_per_lcm_block["r2"]),
                           ("layer.20.global_kv", parent // cache_blocks_per_lcm_block["r1"]), ("layer.1.other", 7))]
    return SimpleNamespace(lcm_block_bytes=parent, fields=fields)


def test_packings_rank_accepted_pins_by_global_token_bytes():
    found = probe.packings(Recipe(), fake_pack, ("swa", "r2", "r1", "tail"), 1, 2)
    # searched: r2 8..15, r1 18..25, tail 98..105; accepted where every plane is within 5 % of the largest
    want = []
    for r2 in range(8, 16):
        for r1 in range(18, 26):
            for tail in range(98, 106):
                planes = (1000, r2 * 100, r1 * 50, tail * 10)
                if all(p >= 0.95 * max(planes) for p in planes):
                    want.append((max(planes) / (r2 * 128) + max(planes) / (r1 * 64), max(planes), r2, r1, tail))
    assert found == sorted(want) and len(found) == 17
    assert {(f[2], f[3]) for f in found} == {(10, 19), (10, 20), (10, 21)}
    assert [f[0] for f in found] == sorted(f[0] for f in found)
    per_token = found[0][1] / (10 * 128) + found[0][1] / (20 * 64)
    assert found[0][0] == per_token and found[0][1] == 1000


def test_strides_report_the_three_fields_of_the_recipes_own_packing():
    assert probe.strides(Recipe(), fake_pack) == {"layer.0.swa": 1000, "layer.2.global_kv": 100,
                                                   "layer.20.global_kv": 50}


def test_usage_errors(tmp_path):
    with pytest.raises(SystemExit) as e:
        probe.main([str(tmp_path), "strides", "v41"])  # no recipe test file in the tree
    assert e.value.code == 2
    (tmp_path / "test/runtime").mkdir(parents=True)
    (tmp_path / "test/runtime/test_deepseek_v41_cache.py").write_text("")
    for argv in (["strides", "v41", "--span", "3"], ["packings", "v41", "--swa-pages", "0"], ["bogus", "v41"]):
        with pytest.raises(SystemExit) as e:
            probe.main([str(tmp_path), *argv])
        assert e.value.code == 2


TREE = os.environ.get("V41_LAYOUT_TS_SRC")


@pytest.mark.skipif(not TREE, reason="set V41_LAYOUT_TS_SRC to a TokenSpeed tree with the V4.1 cache recipe")
def test_strides_on_the_tree_given(tmp_path):
    runner = HERE.parents[1] / "board/no-gpu/no-gpu-run"
    out = subprocess.run([str(runner), sys.executable, str(HERE / "v41_layout_probe.py"), TREE, "strides", "v41",
                          "--dspark"], cwd=tmp_path, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-2000:]
    lines = [l.split() for l in out.stdout.splitlines() if "page_stride_bytes=" in l]
    assert sorted(l[2] for l in lines) == sorted(probe.STRIDE_FIELDS)
    assert all(int(l[3].split("=")[1]) % 256 == 0 for l in lines)
