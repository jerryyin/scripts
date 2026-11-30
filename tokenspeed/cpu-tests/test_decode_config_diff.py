import importlib.util
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("decode_config_diff", HERE / "decode_config_diff.py")
dcd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dcd)

# decode.py's selection, reduced: the same names, annotations and triton.cdiv as the real module, two buckets.
OLD = '''import triton
from tokenspeed_kernel_amd.ops.gfx950.gemm.splitk import check_splitk_counters

DECODE_M_BUCKETS = (16, 32)
MAX_M = DECODE_M_BUCKETS[-1]
_Config = tuple[int, int, int, int, int, int, int, int]

_DECODE_CONFIGS: dict[tuple[int, int], dict[int, _Config]] = {
    (1792, 5120): {16: (16, 32, 256, 1, 2, 2, 4, 8)},
}

_HEURISTIC_TILES: dict[int, tuple[int, int, int, int, int]] = {16: (16, 32, 1, 2, 8), 32: (32, 32, 1, 2, 6)}
_MIN_PROGRAMS = 128


def _heuristic_config(M: int, N: int, K: int, bucket: int) -> _Config:
    block_m, block_n, warps_m, warps_n, num_buffers = _HEURISTIC_TILES[bucket]
    k_tiles = triton.cdiv(K, 128)
    split_k = 2 if triton.cdiv(M, block_m) * triton.cdiv(N, block_n) < _MIN_PROGRAMS and k_tiles % 2 == 0 else 1
    return (block_m, block_n, 128, warps_m, warps_n, num_buffers, split_k, 8)


def _choose_config(M: int, N: int, K: int) -> _Config:
    bucket = next(bound for bound in DECODE_M_BUCKETS if M <= bound)
    tuned = _DECODE_CONFIGS.get((N, K), {}).get(bucket)
    if tuned is not None:
        return tuned
    return _heuristic_config(M, N, K, bucket)
'''
NEW = OLD.replace("    (1792, 5120): {16: (16, 32, 256, 1, 2, 2, 4, 8)},\n",
                  "    (1792, 5120): {16: (16, 32, 256, 1, 2, 2, 4, 8)},\n"
                  "    (5120, 4096): {32: (32, 32, 256, 1, 2, 2, 4, 8)},\n")


def write(tmp_path, old=OLD, new=NEW):
    (tmp_path / "old.py").write_text(old)
    (tmp_path / "new.py").write_text(new)
    return str(tmp_path / "old.py"), str(tmp_path / "new.py")


def test_load_runs_the_selection_without_its_imports(tmp_path):
    old, _ = write(tmp_path)
    ns = dcd.load(old)
    assert ns["_choose_config"](3, 1792, 5120) == (16, 32, 256, 1, 2, 2, 4, 8)
    assert ns["_choose_config"](3, 2048, 1024) == (16, 32, 128, 1, 2, 8, 2, 8)  # heuristic: 64 tiles, split K
    assert ns["_choose_config"](20, 1792, 5120) == (32, 32, 128, 1, 2, 6, 2, 8)


def test_diff_names_only_the_changed_key_and_bucket(tmp_path, capsys):
    old, new = write(tmp_path)
    assert dcd.main([old, new, "--extra", "5120,1152"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "table keys: old 1, new 2; added [(5120, 4096)]; removed []"
    assert "(N=1792, K=5120) [table in new] M=1..32: unchanged" in out
    assert "(N=5120, K=1152) [fallback in new] M=1..32: unchanged" in out
    assert "(N=5120, K=4096) [table in new] M=1..32: changed in buckets 32" in out
    assert ("    bucket 32 (M 17..32, 16 values): (32, 32, 128, 1, 2, 6, 1, 8) -> (32, 32, 256, 1, 2, 2, 4, 8)"
            in out)
    assert out[-1] == "changed (N, K, bucket): [(5120, 4096, 32)]"


def test_identical_revisions_change_nothing(tmp_path, capsys):
    old, _ = write(tmp_path)
    assert dcd.main([old, old]) == 0
    assert capsys.readouterr().out.splitlines()[-1] == "changed (N, K, bucket): []"


def test_missing_name_and_bucket_mismatch_exit_2(tmp_path, capsys):
    old, new = write(tmp_path, new=NEW.replace("_MIN_PROGRAMS = 128\n", ""))
    assert dcd.main([old, new]) == 2
    assert "missing ['_MIN_PROGRAMS']" in capsys.readouterr().err
    old, new = write(tmp_path, new=NEW.replace("(16, 32)", "(16, 32, 64)").replace(
        "_HEURISTIC_TILES[bucket]", "_HEURISTIC_TILES[min(bucket, 32)]"))
    assert dcd.main([old, new]) == 2
    assert "M buckets differ" in capsys.readouterr().err


def test_extra_takes_pairs(tmp_path):
    old, new = write(tmp_path)
    with pytest.raises(SystemExit):
        dcd.main([old, new, "--extra", "5120"])
