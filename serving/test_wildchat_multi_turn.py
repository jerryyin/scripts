"""wildchat_multi_turn.py on a synthetic two-shard fixture (no download, no GPU): redacted conversations dropped, every
language kept, one multi_turn row a conversation with output_length the assistant reply's tokens (capped, at least 1),
unanswered and empty user messages dropped, repeated hashes made unique, a seeded order and a stable SHA-256."""

from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import wildchat_multi_turn as wc  # noqa: E402

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
tokenizers = pytest.importorskip("tokenizers")


def msg(role, content, language="English"):
    return {"role": role, "content": content, "language": language}


def write_fixture(tmp: Path):
    """Two shards (five conversations) and a whitespace tokenizer whose tokens are words."""
    shard0 = [
        {"conversation_hash": "h1", "redacted": False,
         "conversation": [msg("user", "hello there"), msg("assistant", "one two three"),
                          msg("user", "again"), msg("assistant", "a b c d e f")]},
        {"conversation_hash": "h2", "redacted": True,
         "conversation": [msg("user", "secret"), msg("assistant", "x")]},
        {"conversation_hash": "h3", "redacted": False,
         "conversation": [msg("user", "привет", "Russian"), msg("assistant", ""), msg("user", "no reply")]},
    ]
    shard1 = [
        {"conversation_hash": "h1", "redacted": False,  # a repeated hash
         "conversation": [msg("user", "你好", "Chinese"), msg("assistant", "w " * 20)]},
        {"conversation_hash": "h5", "redacted": False,
         "conversation": [msg("user", "  "), msg("assistant", "ignored")]},  # only an empty user turn
    ]
    paths = []
    for i, rows in enumerate((shard0, shard1)):
        p = tmp / f"train-{i:05d}.parquet"
        pq.write_table(pa.Table.from_pylist(rows), p)
        paths.append(p)
    from tokenizers import Tokenizer, models, pre_tokenizers
    vocab = {"[UNK]": 0}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.save(str(tmp / "tokenizer.json"))
    return paths


def test_conversation_turns_pairs_each_user_message_with_its_reply() -> None:
    turns, unanswered, empty = wc.conversation_turns(
        [msg("user", "a"), msg("user", "b"), msg("assistant", "x"), msg("user", " "), msg("assistant", "y"),
         msg("user", "c")])
    assert turns == [("b", "x")] and unanswered == 2 and empty == 1


def test_prepare_writes_one_row_a_conversation_in_seeded_order(tmp_path) -> None:
    shards = write_fixture(tmp_path)
    rows, counts = wc.prepare(shards, tmp_path / "tokenizer.json", seed=0, max_output_tokens=10)
    assert counts["conversations_read"] == 5 and counts["redacted_dropped"] == 1
    assert counts["unanswered_user_messages"] == 1 and counts["empty_user_turns_dropped"] == 1
    assert counts["conversations_without_turns"] == 1 and counts["repeated_hashes"] == 1
    assert counts["rows"] == 3 and counts["turns"] == 4 and counts["output_lengths_capped"] == 1
    by_id = {r["session_id"]: r["turns"] for r in rows}
    assert by_id["h1"] == [{"text": "hello there", "output_length": 3, "delay": 0},
                           {"text": "again", "output_length": 6, "delay": 0}]
    assert by_id["h3"] == [{"text": "привет", "output_length": 1, "delay": 0}]  # an empty reply: at least 1
    assert by_id["h1-2"] == [{"text": "你好", "output_length": 10, "delay": 0}]  # 20 words capped at 10
    order = ["h1", "h3", "h1-2"]
    random.Random(0).shuffle(order)
    assert [r["session_id"] for r in rows] == order
    assert counts["output_tokens"] == 3 + 6 + 1 + 10


def test_cli_prints_the_files_sha256_and_is_deterministic(tmp_path) -> None:
    shards = write_fixture(tmp_path)
    outs = []
    for name in ("a.jsonl", "b.jsonl"):
        argv = [sys.executable, str(HERE / "wildchat_multi_turn.py"), "--tokenizer", str(tmp_path)]
        for s in shards:
            argv += ["--shard", str(s)]
        argv += ["--out", str(tmp_path / name), "--summary-json", str(tmp_path / f"{name}.json")]
        done = subprocess.run(argv, capture_output=True, text=True, check=True)
        summary = json.loads(done.stdout)
        assert summary["sha256"] == wc.file_sha256(tmp_path / name) and summary["rows"] == 3
        assert summary["tokenizer"]["sha256"] == wc.file_sha256(tmp_path / "tokenizer.json")
        assert [s["sha256"] for s in summary["shards"]] == [wc.file_sha256(s) for s in shards]
        outs.append(summary["sha256"])
    assert outs[0] == outs[1]
    lines = (tmp_path / "a.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3 and all(set(json.loads(line)) == {"session_id", "turns"} for line in lines)
    other = subprocess.run([sys.executable, str(HERE / "wildchat_multi_turn.py"), "--tokenizer", str(tmp_path),
                            "--shard", str(shards[0]), "--shard", str(shards[1]), "--out", str(tmp_path / "c.jsonl"),
                            "--seed", "1"], capture_output=True, text=True, check=True)
    assert json.loads(other.stdout)["rows"] == 3
    with pytest.raises(SystemExit):
        wc.main(["--shard", str(shards[0]), "--tokenizer", str(tmp_path / "missing"), "--out", str(tmp_path / "d")])
