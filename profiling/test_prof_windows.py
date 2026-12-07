"""prof.sh windows: one rocprofv3 --collection-period triplet per window (no ROCm, no GPU)."""
import subprocess
from pathlib import Path

PROF = Path(__file__).resolve().parent / "prof.sh"


def windows(*argv: str) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", str(PROF), "windows", *argv], capture_output=True, text=True)


def test_expands_each_repeat_into_triplets_of_one():
    assert windows("1500:5:1 395:5:3").stdout == "1500:5:1 395:5:1 395:5:1 395:5:1\n"


def test_scales_for_msec_units():
    assert windows("2100:5:1 95:5:2", "1000").stdout == "2100000:5000:1 95000:5000:1 95000:5000:1\n"


def test_refuses_a_malformed_triplet_or_scale():
    for argv in (("1500:5",), ("1500:5:1", "0"), ("a:5:1",), ()):
        done = windows(*argv)
        assert done.returncode == 2 and done.stdout == "", argv
