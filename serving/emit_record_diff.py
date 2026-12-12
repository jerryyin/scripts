#!/usr/bin/env python3
"""emit_record_diff.py REF RECORD... [--mask-env VAR ...] [--mask-path OLD=NEW ...] [--mask-re REGEX=NEW ...]
                      [--text-diff REF_FILE NEW_FILE ...] [--json]

What each emitted job runs beside a reference job: REF and every RECORD are emit records of `manage_server.py run
--config C --emit-job` (its stdout, or the `<job>.emit.json` that `keep_point.sh` keeps). For each RECORD it prints
the words of the recipe argv (recipe_argv.argv) added and removed against REF's, in order (difflib), the server_env
names whose values differ, and the measured clients with the AgentX settings a client env overrides (DURATION,
AIPERF_EXTRA_INPUTS, AIPERF_EXPERIMENTAL_FAST, WARMUP_REQUESTS). A per-run path such as the memory watchdog's
directory differs by construction: --mask-env VAR replaces each record's own server_env VAR value with <VAR> in its
argv and server_env before the comparison (repeatable). Records emitted into different directories differ in every
path below them: --mask-path OLD=NEW replaces the literal OLD with NEW, and --mask-re REGEX=NEW each match of the
Python regular expression REGEX (e.g. '/tmp/lrl-[0-9a-f]*=<TMP>' for a worker's TMPDIR link), in every argv word,
server_env value and client env value of REF and each RECORD (both repeatable, applied in the order given, the
--mask-path ones first, after --mask-env). --text-diff REF_FILE NEW_FILE (repeatable) also compares two plain-text
companions of the records, such as the emitted <job>.env and job.job, line by line after the same path masks:
a unified diff of the changed lines. Exit 0 when every RECORD's argv and server_env equal REF's and every
--text-diff pair is equal after masking, 1 when one differs, 2 on a usage error, an unreadable file or a file that
is no emit record.

Promoted from round 16's r16-confirm argv-diff.py (dsv41-mi355-c64-384), which checked that a short run, its fix
and the confirming hour ran r16-hour1's argv but for the watchdog directory."""
from __future__ import annotations

import argparse
import difflib
import json
import re
import sys

CLIENT_ENV = ("DURATION", "AIPERF_EXTRA_INPUTS", "AIPERF_EXPERIMENTAL_FAST", "WARMUP_REQUESTS")


def path_masks(mask_path: list[str], mask_re: list[str]) -> list[tuple[re.Pattern, str]]:
    """--mask-path OLD=NEW (literal) and --mask-re REGEX=NEW as (compiled pattern, replacement), in that order."""
    out = []
    for flag, items, literal in (("--mask-path", mask_path, True), ("--mask-re", mask_re, False)):
        for item in items:
            old, sep, new = item.partition("=")
            if not sep or not old:
                raise ValueError(f"{flag} {item!r} is not OLD=NEW")
            try:
                out.append((re.compile(re.escape(old) if literal else old), new))
            except re.error as error:
                raise ValueError(f"{flag} {item!r}: {error}") from None
    return out


def masked(text: str, paths: list[tuple[re.Pattern, str]]) -> str:
    for pattern, new in paths:
        text = pattern.sub(lambda _m: new, text)
    return text


def text_diff(ref_path: str, new_path: str, paths: list[tuple[re.Pattern, str]]) -> list[str]:
    """The unified diff (no context) of two text files after the path masks; [] when equal."""
    try:
        with open(ref_path, encoding="utf-8") as fh:
            ref = [masked(line, paths) for line in fh.read().splitlines()]
        with open(new_path, encoding="utf-8") as fh:
            new = [masked(line, paths) for line in fh.read().splitlines()]
    except (OSError, UnicodeDecodeError) as error:
        raise ValueError(f"--text-diff: {type(error).__name__}: {error}") from None
    return list(difflib.unified_diff(ref, new, ref_path, new_path, n=0, lineterm=""))


def load(path: str, masks: list[str], paths: list[tuple[re.Pattern, str]] = ()) -> dict:
    """An emit record's argv, server_env and clients, each masked variable's value as <VAR>, then each path mask."""
    try:
        with open(path, encoding="utf-8") as fh:
            record = json.load(fh)
        argv = list(record["recipe_argv"]["argv"])
        env = dict(record["server_env"])
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ValueError(f"{path}: not an emit record ({type(error).__name__}: {error})") from None
    for var in masks:
        value = env.get(var)
        if value:
            argv = [word.replace(value, f"<{var}>") for word in argv]
            env = {k: v.replace(value, f"<{var}>") if isinstance(v, str) else v for k, v in env.items()}
    if paths:
        argv = [masked(word, paths) for word in argv]
        env = {k: masked(v, paths) if isinstance(v, str) else v for k, v in env.items()}
    clients = [{"name": c.get("name"),
                "env": {k: masked(c["env"][k], paths) if isinstance(c["env"][k], str) else c["env"][k]
                        for k in CLIENT_ENV if k in (c.get("env") or {})}}
               for c in record.get("clients") or []]
    return {"argv": argv, "server_env": env, "clients": clients}


def compare(ref: dict, other: dict) -> dict:
    words = [w for w in difflib.ndiff(ref["argv"], other["argv"]) if w[:1] in "+-"]
    names = sorted(k for k in set(ref["server_env"]) | set(other["server_env"])
                   if ref["server_env"].get(k) != other["server_env"].get(k))
    return {"argv_changes": words, "server_env_differs": names, "clients": other["clients"],
            "same": not words and not names}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="emit_record_diff.py", description=__doc__.split("\n\n")[1])
    ap.add_argument("ref")
    ap.add_argument("record", nargs="+")
    ap.add_argument("--mask-env", action="append", default=[], metavar="VAR")
    ap.add_argument("--mask-path", action="append", default=[], metavar="OLD=NEW")
    ap.add_argument("--mask-re", action="append", default=[], metavar="REGEX=NEW")
    ap.add_argument("--text-diff", action="append", nargs=2, default=[], metavar=("REF_FILE", "NEW_FILE"))
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    try:
        paths = path_masks(a.mask_path, a.mask_re)
        ref = load(a.ref, a.mask_env, paths)
        results = {path: compare(ref, load(path, a.mask_env, paths)) for path in a.record}
        texts = {f"{r} -> {n}": text_diff(r, n, paths) for r, n in a.text_diff}
    except ValueError as error:
        print(f"emit_record_diff.py: {error}", file=sys.stderr)
        return 2
    if a.json:
        print(json.dumps({**results, **({"text_diffs": texts} if a.text_diff else {})}, indent=1))
    else:
        for path, res in results.items():
            print(f"== {path}: {'same as' if res['same'] else 'differs from'} {a.ref}")
            print("  argv changes:", res["argv_changes"] or "none")
            print("  server_env differs in:", res["server_env_differs"] or "none")
            print("  clients:", ", ".join(c["name"] + (f" {c['env']}" if c["env"] else "") for c in res["clients"]))
        for pair, lines in texts.items():
            print(f"== text {pair}: {'differs' if lines else 'same'}")
            print("".join(f"  {line}\n" for line in lines[2:]), end="")
    same = all(res["same"] for res in results.values()) and not any(texts.values())
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
