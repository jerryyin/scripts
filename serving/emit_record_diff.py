#!/usr/bin/env python3
"""emit_record_diff.py REF RECORD... [--mask-env VAR ...] [--json]

What each emitted job runs beside a reference job: REF and every RECORD are emit records of `manage_server.py run
--config C --emit-job` (its stdout, or the `<job>.emit.json` that `keep_point.sh` keeps). For each RECORD it prints
the words of the recipe argv (recipe_argv.argv) added and removed against REF's, in order (difflib), the server_env
names whose values differ, and the measured clients with the AgentX settings a client env overrides (DURATION,
AIPERF_EXTRA_INPUTS, AIPERF_EXPERIMENTAL_FAST, WARMUP_REQUESTS). A per-run path such as the memory watchdog's
directory differs by construction: --mask-env VAR replaces each record's own server_env VAR value with <VAR> in its
argv and server_env before the comparison (repeatable). Exit 0 when every RECORD's argv and server_env equal REF's
after masking, 1 when one differs, 2 on a usage error or a file that is no emit record.

Promoted from round 16's r16-confirm argv-diff.py (dsv41-mi355-c64-384), which checked that a short run, its fix
and the confirming hour ran r16-hour1's argv but for the watchdog directory."""
from __future__ import annotations

import argparse
import difflib
import json
import sys

CLIENT_ENV = ("DURATION", "AIPERF_EXTRA_INPUTS", "AIPERF_EXPERIMENTAL_FAST", "WARMUP_REQUESTS")


def load(path: str, masks: list[str]) -> dict:
    """An emit record's argv, server_env and clients, each masked variable's value as <VAR>."""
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
    clients = [{"name": c.get("name"),
                "env": {k: c["env"][k] for k in CLIENT_ENV if k in (c.get("env") or {})}}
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
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    try:
        ref = load(a.ref, a.mask_env)
        results = {path: compare(ref, load(path, a.mask_env)) for path in a.record}
    except ValueError as error:
        print(f"emit_record_diff.py: {error}", file=sys.stderr)
        return 2
    if a.json:
        print(json.dumps(results, indent=1))
    else:
        for path, res in results.items():
            print(f"== {path}: {'same as' if res['same'] else 'differs from'} {a.ref}")
            print("  argv changes:", res["argv_changes"] or "none")
            print("  server_env differs in:", res["server_env_differs"] or "none")
            print("  clients:", ", ".join(c["name"] + (f" {c['env']}" if c["env"] else "") for c in res["clients"]))
    return 0 if all(res["same"] for res in results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
