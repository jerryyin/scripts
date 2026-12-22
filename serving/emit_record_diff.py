#!/usr/bin/env python3
"""emit_record_diff.py REF RECORD... [--mask-env VAR ...] [--mask-path OLD=NEW ...] [--mask-re REGEX=NEW ...]
                     [--text-diff REF_FILE NEW_FILE ...] [--env REF_ENV RECORD_ENV ...] [--env-beside]
                     [--effective-env] [--variant-id] [--processes] [--json]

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
a unified diff of the changed lines. Exit 0 when every RECORD's argv and server_env equal REF's after masking, every
--text-diff pair is equal after masking and every env-file pair's variables are (below), 1 when one differs, 2 on a
usage error, an unreadable file, a file that is no emit record or an env file that does not source.

Job env files (ENV_FILE_RULE): the job sources its env files (`--env-file`, e.g. the TOKENSPEED_DSV41_* switches and
TS_BIN of an emitted `<job>.env`) before it starts the server, so they are part of what the job runs but not of the
emit record. --env REF_ENV RECORD_ENV (repeatable) compares two such files; --env-beside compares the `<job>.env`
beside REF's `<job>.emit.json` with the one beside each RECORD's (a missing one is exit 2). Each file is sourced
as the job sources it, `set -a; . FILE` in a clean `env -i PATH=/usr/bin:/bin bash --noprofile --norc`, and the
variables it leaves (less PWD, SHLVL, _ and an unchanged PATH) are compared: added, removed and changed variables
with their values. --mask-env VAR applies here too: the file's own VAR value, and with --env-beside the paired
record's server_env VAR value, become <VAR> in every value. With an env-file comparison --json prints
{"records": {RECORD: ...}, "env_files": [{"ref", "record", "added", "removed", "changed", "same"}, ...]};
without one its output is unchanged ({RECORD: ...}).

The server's environment (EFFECTIVE_ENV_RULE): --effective-env (implies --env-beside) composes, per record, the
variables of its <job>.env (as above), then its server_env (manage_server.py's --server-env words, which the recipe
and the server inherit), then the recipe's own exports (recipe_argv.env; a null value unsets), and compares REF's
with each RECORD's (added, removed, changed; masked; a difference counts toward exit 1): a switch moved from the
env file into a recipe variable (RECIPE_KV_E4M3=on exporting TOKENSPEED_DSV41_KV_E4M3=1) is the same server
environment but for the RECIPE_ variable itself. What the job script exports on its own (AMD_TRACKING_ROOT, a
default SMG_ZMQ_SOCKET_DIR) and manage_server.py's runtime variables (the GPU list) are not in the records and not
compared. --variant-id adds the recipe's variant_id items (comma-separated) added and removed against REF's
(information: it does not change the exit status, the argv and environment decide it). Both are printed per RECORD
after its clients line, and in --json as the RECORD's "effective_env" and "variant_id_changes".

The recipe's other processes (PROCESSES_RULE): --processes also compares, per process the recipe record names, what
it runs: the engine's own exports (recipe_argv.env, as "engine env"), the frontend (recipe_argv.frontend: argv words
by difflib, env, and its other fields: pythonpath, wait_for_engine, port, exec), the sidecar (recipe_argv.service) and
each recipe_service_add service by name (recipe_argv.services[]: argv words, env, ready, timeout, preamble, log); a
process only one record has is added or removed. --mask-env and the path masks apply to every word and value. Printed
per RECORD as "processes:" lines; in --json the RECORD's "processes" ({NAME: {"added"|"removed"} or {"argv_changes",
"env_added", "env_removed", "env_changed", "fields_changed"}} for every process that differs); a difference counts
toward exit 1. Without it the output is unchanged: reference jobs whose router or Mooncake services differ (ATOM's
RECIPE_MOONCAKE_PROTOCOL=tcp changes only its owners' words and an engine export) need it to show the change.

Promoted from round 16's r16-confirm argv-diff.py (dsv41-mi355-c64-384), which checked that a short run, its fix
and the confirming hour ran r16-hour1's argv but for the watchdog directory."""
from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import subprocess
import sys

CLIENT_ENV = ("DURATION", "AIPERF_EXTRA_INPUTS", "AIPERF_EXPERIMENTAL_FAST", "WARMUP_REQUESTS")
ENV_FILE_RULE = ("a job env file's variables: `set -a; . FILE` in `env -i PATH=/usr/bin:/bin bash --noprofile "
                 "--norc`, then `env -0`, less PWD, SHLVL, _ and PATH when it stays /usr/bin:/bin")
CLEAN_PATH = "/usr/bin:/bin"
SHELL_VARS = ("PWD", "SHLVL", "_")
PROCESS_FIELDS = {"frontend": ("pythonpath", "wait_for_engine", "port", "exec"), "service": ("ready", "log"),
                  "services": ("ready", "timeout", "preamble", "log")}
EFFECTIVE_ENV_RULE = ("the server's environment as the records define it: the <job>.env's variables (ENV_FILE_RULE), "
                      "overlaid by the record's server_env, overlaid by the recipe's recipe_argv.env (null: unset)")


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
    raw = dict(env)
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
    recipe_env = record["recipe_argv"].get("env") or {}
    variant_id = record["recipe_argv"].get("variant_id") or ""
    return {"argv": argv, "server_env": env, "clients": clients, "raw_server_env": raw, "recipe_env": recipe_env,
            "variant_id": variant_id, "processes": processes(record["recipe_argv"], raw, masks, paths)}


def processes(recipe: dict, raw_env: dict, masks: list[str], paths: list[tuple[re.Pattern, str]]) -> dict:
    """PROCESSES_RULE: {NAME: {"argv", "env", "fields"}} of the recipe record's processes besides the engine argv,
    each word and value masked as load() masks argv (the --mask-env values of the record's server_env, then paths)."""
    def mask(value):
        if not isinstance(value, str):
            return value
        for var in masks:
            if raw_env.get(var):
                value = value.replace(raw_env[var], f"<{var}>")
        return masked(value, paths) if paths else value

    def entry(argv, env, fields):
        return {"argv": [mask(w) for w in argv or []], "env": {k: mask(v) for k, v in (env or {}).items()},
                "fields": {k: mask(v) for k, v in fields.items()}}

    out = {"engine env": entry([], recipe.get("env"), {})}
    if recipe.get("frontend"):
        f = recipe["frontend"]
        out["frontend"] = entry(f.get("argv"), f.get("env"), {k: f.get(k) for k in PROCESS_FIELDS["frontend"]})
    if recipe.get("service"):
        s = recipe["service"]
        out["service"] = entry(s.get("argv"), s.get("env"), {k: s.get(k) for k in PROCESS_FIELDS["service"]})
    for s in recipe.get("services") or []:
        out[f"services[{s.get('name')}]"] = entry(s.get("argv"), s.get("env"),
                                                   {k: s.get(k) for k in PROCESS_FIELDS["services"]})
    return out


def compare_processes(ref: dict, other: dict) -> dict:
    """PROCESSES_RULE: the processes of two loaded records that differ, by name."""
    out = {}
    for name in sorted(set(ref) | set(other), key=lambda n: (n not in ref, list(ref).index(n) if n in ref else 0, n)):
        if name not in other:
            out[name] = {"removed": True}
            continue
        if name not in ref:
            out[name] = {"added": True}
            continue
        a, b = ref[name], other[name]
        res = {"argv_changes": [w for w in difflib.ndiff(a["argv"], b["argv"]) if w[:1] in "+-"],
               "env_added": {k: b["env"][k] for k in sorted(set(b["env"]) - set(a["env"]))},
               "env_removed": {k: a["env"][k] for k in sorted(set(a["env"]) - set(b["env"]))},
               "env_changed": {k: [a["env"][k], b["env"][k]] for k in sorted(set(a["env"]) & set(b["env"]))
                               if a["env"][k] != b["env"][k]},
               "fields_changed": {k: [a["fields"].get(k), b["fields"].get(k)]
                                  for k in sorted(set(a["fields"]) | set(b["fields"]))
                                  if a["fields"].get(k) != b["fields"].get(k)}}
        if any(res.values()):
            out[name] = {k: v for k, v in res.items() if v}
    return out


def compare(ref: dict, other: dict) -> dict:
    words = [w for w in difflib.ndiff(ref["argv"], other["argv"]) if w[:1] in "+-"]
    names = sorted(k for k in set(ref["server_env"]) | set(other["server_env"])
                   if ref["server_env"].get(k) != other["server_env"].get(k))
    return {"argv_changes": words, "server_env_differs": names, "clients": other["clients"],
            "same": not words and not names}


def source_env(path: str, masks: list[str], mask_values: dict | None = None,
               paths: list[tuple[re.Pattern, str]] = ()) -> dict:
    """ENV_FILE_RULE: the variables PATH leaves after `set -a; . PATH` in a clean shell, masked: each VAR of masks
    whose value (the file's own, else mask_values[VAR]) is non-empty is replaced by <VAR> in every value, then each
    --mask-path / --mask-re mask is applied to every value, as load() does for argv and server_env."""
    if not os.path.isfile(path):
        raise ValueError(f"{path}: no env file")
    done = subprocess.run(["env", "-i", f"PATH={CLEAN_PATH}", "bash", "--noprofile", "--norc", "-c",
                           'set -a; . "$1" || exit 3; env -0', "_", path], capture_output=True)
    if done.returncode != 0:
        raise ValueError(f"{path}: sourcing it failed (exit {done.returncode}): "
                         f"{done.stderr.decode(errors='replace').strip()}")
    env = {}
    for item in done.stdout.decode(errors="surrogateescape").split("\0"):
        if "=" in item:
            k, v = item.split("=", 1)
            env[k] = v
    for k in SHELL_VARS:
        env.pop(k, None)
    if env.get("PATH") == CLEAN_PATH:
        del env["PATH"]
    for var in masks:
        value = env.get(var) or (mask_values or {}).get(var)
        if value:
            env = {k: v.replace(value, f"<{var}>") for k, v in env.items()}
    return {k: masked(v, paths) for k, v in env.items()} if paths else env


def compare_env(ref_path: str, ref: dict, rec_path: str, rec: dict) -> dict:
    added = {k: rec[k] for k in sorted(set(rec) - set(ref))}
    removed = {k: ref[k] for k in sorted(set(ref) - set(rec))}
    changed = {k: [ref[k], rec[k]] for k in sorted(set(ref) & set(rec)) if ref[k] != rec[k]}
    return {"ref": ref_path, "record": rec_path, "added": added, "removed": removed, "changed": changed,
            "same": not (added or removed or changed)}


def effective_env(env_file: dict, rec: dict, masks: list[str], paths: list[tuple[re.Pattern, str]] = ()) -> dict:
    """EFFECTIVE_ENV_RULE over a sourced (masked) env file and a loaded record, masked as source_env masks."""
    env = {**env_file, **{k: v for k, v in rec["raw_server_env"].items() if isinstance(v, str)}}
    for k, v in rec["recipe_env"].items():
        if v is None:
            env.pop(k, None)
        else:
            env[k] = str(v)
    for var in masks:
        value = rec["raw_server_env"].get(var)
        if value:
            env = {k: v.replace(value, f"<{var}>") for k, v in env.items()}
    return {k: masked(v, paths) for k, v in env.items()} if paths else env


def beside(record_path: str) -> str:
    """The `<job>.env` an emission wrote beside `<job>.emit.json`."""
    if not record_path.endswith(".emit.json"):
        raise ValueError(f"{record_path}: --env-beside needs a <job>.emit.json")
    return record_path[:-len(".emit.json")] + ".env"


def print_env_diff(res: dict, header: str) -> None:
    print(header)
    for kind in ("added", "removed"):
        print(f"  {kind}:" + ("" if res[kind] else " none"))
        for k, v in res[kind].items():
            print(f"    {k}={v}")
    print("  changed:" + ("" if res["changed"] else " none"))
    for k, (old, new) in res["changed"].items():
        print(f"    {k}: {old} -> {new}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="emit_record_diff.py", description=__doc__.split("\n\n")[1])
    ap.add_argument("ref")
    ap.add_argument("record", nargs="+")
    ap.add_argument("--mask-env", action="append", default=[], metavar="VAR")
    ap.add_argument("--mask-path", action="append", default=[], metavar="OLD=NEW")
    ap.add_argument("--mask-re", action="append", default=[], metavar="REGEX=NEW")
    ap.add_argument("--text-diff", action="append", nargs=2, default=[], metavar=("REF_FILE", "NEW_FILE"))
    ap.add_argument("--env", nargs=2, action="append", default=[], metavar=("REF_ENV", "RECORD_ENV"),
                    help="compare two job env files (ENV_FILE_RULE), repeatable")
    ap.add_argument("--env-beside", action="store_true",
                    help="compare the <job>.env beside REF's <job>.emit.json with the one beside each RECORD's")
    ap.add_argument("--effective-env", action="store_true",
                    help="compare the server's environment: <job>.env + server_env + recipe_argv.env (EFFECTIVE_ENV_RULE)")
    ap.add_argument("--variant-id", action="store_true", help="print the recipe variant_id items added and removed")
    ap.add_argument("--processes", action="store_true",
                    help="also compare the engine's exports, the frontend, the sidecar and each service (PROCESSES_RULE)")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    try:
        paths = path_masks(a.mask_path, a.mask_re)
        ref = load(a.ref, a.mask_env, paths)
        loaded = {path: load(path, a.mask_env, paths) for path in a.record}
        results = {path: compare(ref, rec) for path, rec in loaded.items()}
        texts = {f"{r} -> {n}": text_diff(r, n, paths) for r, n in a.text_diff}
        envs = []
        pairs = [(r, o, None, None) for r, o in a.env]
        if a.env_beside or a.effective_env:
            pairs += [(beside(a.ref), beside(p), ref["raw_server_env"], loaded[p]["raw_server_env"]) for p in a.record]
        sourced = {}
        for ref_env, rec_env, ref_vals, rec_vals in pairs:
            sourced[ref_env] = source_env(ref_env, a.mask_env, ref_vals, paths)
            sourced[rec_env] = source_env(rec_env, a.mask_env, rec_vals, paths)
            envs.append(compare_env(ref_env, sourced[ref_env], rec_env, sourced[rec_env]))
        for path, res in results.items():
            if a.effective_env:
                eff = compare_env(a.ref, effective_env(sourced[beside(a.ref)], ref, a.mask_env, paths),
                                  path, effective_env(sourced[beside(path)], loaded[path], a.mask_env, paths))
                res["effective_env"] = eff
                res["same"] = res["same"] and eff["same"]
            if a.processes:
                res["processes"] = compare_processes(ref["processes"], loaded[path]["processes"])
                res["same"] = res["same"] and not res["processes"]
            if a.variant_id:
                res["variant_id_changes"] = [w for w in difflib.ndiff(ref["variant_id"].split(","),
                                                                      loaded[path]["variant_id"].split(","))
                                             if w[:1] in "+-"]
    except ValueError as error:
        print(f"emit_record_diff.py: {error}", file=sys.stderr)
        return 2
    if a.json:
        out = {"records": results, "env_files": envs} if pairs else dict(results)
        if a.text_diff:
            out["text_diffs"] = texts
        print(json.dumps(out, indent=1))
    else:
        for path, res in results.items():
            print(f"== {path}: {'same as' if res['same'] else 'differs from'} {a.ref}")
            print("  argv changes:", res["argv_changes"] or "none")
            print("  server_env differs in:", res["server_env_differs"] or "none")
            print("  clients:", ", ".join(c["name"] + (f" {c['env']}" if c["env"] else "") for c in res["clients"]))
            if "variant_id_changes" in res:
                print("  variant_id changes:", res["variant_id_changes"] or "none")
            if "effective_env" in res:
                print_env_diff(res["effective_env"], "  effective server env (EFFECTIVE_ENV_RULE)")
            if "processes" in res:
                print("  processes:" + ("" if res["processes"] else " none differ"))
                for name, diff in res["processes"].items():
                    print(f"    {name}: " + "; ".join(f"{k} {v}" for k, v in diff.items()))
        for res in envs:
            print_env_diff(res, f"== env {res['record']}: {'same as' if res['same'] else 'differs from'} {res['ref']}")
        for pair, lines in texts.items():
            print(f"== text {pair}: {'differs' if lines else 'same'}")
            print("".join(f"  {line}\n" for line in lines[2:]), end="")
    same = (all(res["same"] for res in results.values()) and all(res["same"] for res in envs)
            and not any(texts.values()))
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
