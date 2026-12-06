"""CPU tests of expert_plan.py on a synthetic vLLM expert plan archive."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import expert_plan  # noqa: E402


def plan(tmp_path, p2l, name="plan.npz", key="phys2log"):
    path = tmp_path / name
    np.savez(path, **{key: np.asarray(p2l, dtype=np.int32)})
    return path


def test_replicas_per_layer_and_grouped(tmp_path):
    # 3 layers of 6 experts in 8 slots: two with expert 0 thrice, one with experts 1 and 2 twice
    layers = [[0, 1, 2, 3, 4, 5, 0, 0], [0, 1, 2, 3, 4, 5, 0, 0], [0, 1, 2, 3, 4, 5, 1, 2]]
    path = plan(tmp_path, layers)
    p2l = expert_plan.read_plan(str(path))
    assert p2l.shape == (3, 8) and p2l.dtype == np.int64
    assert expert_plan.replica_histograms(p2l) == [{1: 5, 3: 1}, {1: 5, 3: 1}, {1: 4, 2: 2}]
    out = tmp_path / "r.json"
    r = subprocess.run([sys.executable, str(HERE / "expert_plan.py"), "replicas", str(path), "--json", str(out)],
                       capture_output=True, text=True, check=True)
    assert r.stdout.splitlines() == ["3 layers, 6 experts, 8 slots", "2 layers: {1: 5, 3: 1}", "1 layers: {1: 4, 2: 2}"]
    doc = json.loads(out.read_text())
    assert doc["slots"] == 8 and doc["replicas_per_layer"][2] == {"1": 4, "2": 2}


def test_refuses_other_archives(tmp_path):
    with pytest.raises(ValueError, match="no phys2log"):
        expert_plan.read_plan(str(plan(tmp_path, [[0, 1]], key="other")))
    with pytest.raises(ValueError, match="not a \\[layers, slots\\]"):
        expert_plan.read_plan(str(plan(tmp_path, [0, 1], name="flat.npz")))
    r = subprocess.run([sys.executable, str(HERE / "expert_plan.py"), "replicas", str(tmp_path / "missing.npz")],
                       capture_output=True, text=True)
    assert r.returncode == 2
