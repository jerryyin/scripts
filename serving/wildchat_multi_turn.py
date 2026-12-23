#!/usr/bin/env python3
"""Prepare allenai/WildChat-1M conversations as an AIPerf multi_turn dataset file (one JSON row a conversation).

The drift check's traffic (dsv41-mi355-dep8-rebuild-on-main r1-drift section 5.1): real user-ChatGPT conversations,
every language, replayed at C=1024 by serving/manage_server.py's aiperf-dataset client (AIPERF_DATASET_RULE).

  wildchat_multi_turn.py --shard train-00000-of-00014.parquet --shard train-00001-of-00014.parquet \\
      --tokenizer DIR_OR_TOKENIZER_JSON --out wildchat.multi_turn.jsonl [--seed 0] [--max-output-tokens 4096]

Per conversation (shards read in the order given, rows in file order): conversations flagged `redacted` are dropped;
every language is kept. Each user message followed by an assistant message is a turn {"text": the user message,
"output_length": the assistant message's tokens under --tokenizer (the checkpoint's tokenizer.json, no special tokens,
no chat template), at least 1 and at most --max-output-tokens, "delay": 0}; a user message with no assistant reply
after it and a turn whose user text is empty are dropped (counted), and a conversation left with no turn is dropped.
The row is {"session_id": the conversation_hash (a repeated hash gets "-2", "-3", ... in reading order), "turns": [...]}.
Rows are written in a seeded order (random.Random(seed).shuffle of the reading order), JSON with ensure_ascii=False and
sorted keys, one a line; the file's SHA-256 and the counts are printed as one JSON line (and to --summary-json).
The output is a function of the shards' bytes, the tokenizer file and the options. No GPU.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path

DEFAULT_MAX_OUTPUT_TOKENS = 4096


def tokenizer_file(path: str) -> Path:
    """The tokenizer.json of a checkpoint directory, or the file itself."""
    p = Path(path)
    p = p / "tokenizer.json" if p.is_dir() else p
    if not p.is_file():
        raise SystemExit(f"--tokenizer {path}: no tokenizer.json")
    return p


def conversation_turns(messages):
    """[(user text, assistant text)] of one WildChat conversation (role/content dicts in order), and the counts of
    user messages with no assistant reply after them and of turns with empty user text."""
    turns, unanswered, empty = [], 0, 0
    pending = None
    for m in messages:
        role, text = m.get("role"), m.get("content") or ""
        if role == "user":
            if pending is not None:
                unanswered += 1
            pending = text
        elif role == "assistant" and pending is not None:
            if pending.strip():
                turns.append((pending, text))
            else:
                empty += 1
            pending = None
    if pending is not None:
        unanswered += 1
    return turns, unanswered, empty


def read_conversations(shards):
    """(conversation_hash, messages, redacted) of every row of the parquet shards, in order."""
    import pyarrow.parquet as pq
    for shard in shards:
        table = pq.read_table(shard, columns=["conversation_hash", "conversation", "redacted"])
        for row in table.to_pylist():
            yield row["conversation_hash"], row["conversation"] or [], bool(row["redacted"])


def prepare(shards, tokenizer_path, seed=0, max_output_tokens=DEFAULT_MAX_OUTPUT_TOKENS):
    """(rows, counts): the multi_turn rows in seeded order and the preparation's counts (module docstring)."""
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(tokenizer_path))
    counts = {"conversations_read": 0, "redacted_dropped": 0, "unanswered_user_messages": 0,
              "empty_user_turns_dropped": 0, "conversations_without_turns": 0, "repeated_hashes": 0,
              "output_lengths_capped": 0}
    convs, seen = [], {}
    for chash, messages, redacted in read_conversations(shards):
        counts["conversations_read"] += 1
        if redacted:
            counts["redacted_dropped"] += 1
            continue
        turns, unanswered, empty = conversation_turns(messages)
        counts["unanswered_user_messages"] += unanswered
        counts["empty_user_turns_dropped"] += empty
        if not turns:
            counts["conversations_without_turns"] += 1
            continue
        n = seen.get(chash, 0) + 1
        seen[chash] = n
        if n > 1:
            counts["repeated_hashes"] += 1
        convs.append((chash if n == 1 else f"{chash}-{n}", turns))
    answers = [a for _, turns in convs for _, a in turns]
    lengths = [len(e.ids) for e in tok.encode_batch(answers, add_special_tokens=False)] if answers else []
    rows, k = [], 0
    for sid, turns in convs:
        out = []
        for user, _ in turns:
            n = lengths[k]
            k += 1
            if n > max_output_tokens:
                counts["output_lengths_capped"] += 1
            out.append({"text": user, "output_length": max(1, min(n, max_output_tokens)), "delay": 0})
        rows.append({"session_id": sid, "turns": out})
    random.Random(seed).shuffle(rows)
    counts.update(rows=len(rows), turns=sum(len(r["turns"]) for r in rows),
                  output_tokens=sum(t["output_length"] for r in rows for t in r["turns"]))
    return rows, counts


def write_rows(rows, out: Path) -> str:
    """Write the rows as JSONL; return the file's SHA-256."""
    h = hashlib.sha256()
    with open(out, "wb") as fh:
        for row in rows:
            line = (json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode()
            h.update(line)
            fh.write(line)
    return h.hexdigest()


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shard", action="append", required=True, help="a WildChat-1M parquet shard (repeat, in order)")
    ap.add_argument("--tokenizer", required=True, help="the checkpoint directory or its tokenizer.json")
    ap.add_argument("--out", required=True, help="the multi_turn JSONL to write")
    ap.add_argument("--seed", type=int, default=0, help="seed of the rows' order (default 0)")
    ap.add_argument("--max-output-tokens", type=int, default=DEFAULT_MAX_OUTPUT_TOKENS,
                    help=f"cap of a turn's output_length (default {DEFAULT_MAX_OUTPUT_TOKENS})")
    ap.add_argument("--summary-json", help="also write the printed summary here")
    a = ap.parse_args(argv)
    if a.max_output_tokens < 1:
        ap.error("--max-output-tokens must be positive")
    tok = tokenizer_file(a.tokenizer)
    rows, counts = prepare(a.shard, tok, a.seed, a.max_output_tokens)
    digest = write_rows(rows, Path(a.out))
    summary = {"out": os.path.abspath(a.out), "sha256": digest, "bytes": os.path.getsize(a.out), **counts,
               "seed": a.seed, "max_output_tokens": a.max_output_tokens,
               "shards": [{"path": os.path.abspath(s), "sha256": file_sha256(s)} for s in a.shard],
               "tokenizer": {"path": str(tok.resolve()), "sha256": file_sha256(tok)}}
    text = json.dumps(summary, sort_keys=True)
    print(text)
    if a.summary_json:
        Path(a.summary_json).write_text(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
