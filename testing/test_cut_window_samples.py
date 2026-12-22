"""cut_window_samples.py keeps the named sample lines byte for byte, with reproducible gzip bytes."""
import gzip
import subprocess
import sys
from pathlib import Path

TOOL = Path(__file__).resolve().parent / "cut_window_samples.py"


def window(tmp_path: Path) -> Path:
    with gzip.open(tmp_path / "samples.jsonl.gz", "wb") as out:
        out.write(b"".join(b'{"t": %d}\n' % i for i in range(5)))
    return tmp_path


def run(*argv: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(TOOL), *argv], capture_output=True, text=True)


def test_keeps_the_lines_in_order_and_writes_the_same_bytes_twice(tmp_path):
    a, b_dir = tmp_path / "a", tmp_path / "b"
    for d in (a, b_dir):
        d.mkdir()
        window(d)
    assert run(str(a), "3,0").returncode == 0 and run(str(b_dir), "3,0").returncode == 0
    assert gzip.open(a / "samples.jsonl.gz").read() == b'{"t": 3}\n{"t": 0}\n'
    assert (a / "samples.jsonl.gz").read_bytes() == (b_dir / "samples.jsonl.gz").read_bytes()


def test_an_index_outside_the_file_changes_nothing(tmp_path):
    before = (window(tmp_path) / "samples.jsonl.gz").read_bytes()
    done = run(str(tmp_path), "1,9")
    assert done.returncode == 2 and "not lines 0-4" in done.stderr
    assert (tmp_path / "samples.jsonl.gz").read_bytes() == before


def test_plain_writes_samples_jsonl_and_no_gz(tmp_path):
    """r2-ct-fix: triton-investigations tracks no .gz, so a fixture cut there had to be decompressed by hand"""
    window(tmp_path)
    done = run(str(tmp_path), "4,1", "--plain")
    assert done.returncode == 0 and done.stdout.strip().endswith("samples.jsonl")
    assert (tmp_path / "samples.jsonl").read_bytes() == b'{"t": 4}\n{"t": 1}\n'
    assert not (tmp_path / "samples.jsonl.gz").exists()
    # a plain window is cut in place, plain
    assert run(str(tmp_path), "1").returncode == 0
    assert (tmp_path / "samples.jsonl").read_bytes() == b'{"t": 1}\n'
    assert not (tmp_path / "samples.jsonl.gz").exists()


def test_a_window_without_samples_is_refused(tmp_path):
    done = run(str(tmp_path), "0")
    assert done.returncode == 2 and "no samples.jsonl.gz or samples.jsonl" in done.stderr
