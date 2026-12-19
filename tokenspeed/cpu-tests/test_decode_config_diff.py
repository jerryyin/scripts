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


# decode.py from TokenSpeed d64f2b0bb on: _choose_config takes fp32_scales and an FP32 block-scale table comes first.
FP32 = NEW.replace("def _choose_config(M: int, N: int, K: int) -> _Config:\n",
                   "def _choose_config(M: int, N: int, K: int, fp32_scales: bool) -> _Config:\n").replace(
    "    tuned = _DECODE_CONFIGS.get((N, K), {}).get(bucket)\n    if tuned is not None:",
    "    tuned = (_FP32_DECODE_CONFIGS if fp32_scales else {}).get((N, K), {}).get(bucket)\n"
    "    if tuned is None:\n        tuned = _DECODE_CONFIGS.get((N, K), {}).get(bucket)\n    if tuned is not None:").replace(
    "_HEURISTIC_TILES: dict", "_FP32_DECODE_CONFIGS: dict[tuple[int, int], dict[int, _Config]] = {\n"
    "    (1792, 5120): {16: (16, 64, 256, 1, 4, 2, 4, 8)},\n}\n\n_HEURISTIC_TILES: dict")


def test_a_revision_whose_choose_config_takes_fp32_scales_is_read_as_ue8m0(tmp_path, capsys):
    """A tree since d64f2b0bb (_choose_config(M, N, K, fp32_scales)) against one before it and against itself: each
    is called as compile_check.py's mxfp8_decode calls it, fp32_scales=False, so its FP32-only entry is no change."""
    old, new = write(tmp_path, new=FP32)
    ns = dcd.load(new)
    assert "fp32_scales" in dcd.inspect.signature(ns["_choose_config"]).parameters
    assert ns["_choose_config"](3, 1792, 5120, True) == (16, 64, 256, 1, 4, 2, 4, 8)
    assert dcd.choose(ns, 3, 1792, 5120) == (16, 32, 256, 1, 2, 2, 4, 8)
    assert dcd.main([old, new]) == 0
    out = capsys.readouterr().out.splitlines()
    assert "(N=1792, K=5120) [table in new] M=1..32: unchanged" in out
    assert out[-1] == "changed (N, K, bucket): [(5120, 4096, 32)]"
    assert dcd.main([new, new]) == 0
    assert capsys.readouterr().out.splitlines()[-1] == "changed (N, K, bucket): []"


def test_a_bucket_past_the_heuristic_tiles_without_a_tuned_config_has_none(tmp_path, capsys):
    """Buckets past 256 rows (here 64 past 32) have no heuristic tile: a shape without a tuned config there is not
    the decode GEMM's (None), not a KeyError; a tuned config added there is a change from None."""
    wide = FP32.replace("DECODE_M_BUCKETS = (16, 32)", "DECODE_M_BUCKETS = (16, 32, 64)")
    tuned = wide.replace("    (5120, 4096): {32: (32, 32, 256, 1, 2, 2, 4, 8)},\n",
                         "    (5120, 4096): {32: (32, 32, 256, 1, 2, 2, 4, 8), 64: (64, 32, 128, 2, 1, 4, 1, 8)},\n")
    old, new = write(tmp_path, old=wide, new=tuned)
    ns = dcd.load(old)
    assert dcd.choose(ns, 40, 1792, 5120) is None and dcd.choose(ns, 32, 1792, 5120) == (32, 32, 128, 1, 2, 6, 2, 8)
    assert dcd.main([old, new]) == 0
    out = capsys.readouterr().out.splitlines()
    assert "(N=1792, K=5120) [table in new] M=1..64: unchanged" in out
    assert "    bucket 64 (M 33..64, 32 values): None -> (64, 32, 128, 2, 1, 4, 1, 8)" in out
    assert out[-1] == "changed (N, K, bucket): [(5120, 4096, 64)]"
