#!/usr/bin/env python3
"""emit_record_diff.py REF RECORD... [--mask-env VAR ...] [--mask-path OLD=NEW ...] [--mask-re REGEX=NEW ...]
                     [--text-diff REF_FILE NEW_FILE ...] [--env REF_ENV RECORD_ENV ...] [--env-beside]
                     [--effective-env] [--variant-id] [--processes] [--canonical-flags] [--whole-job] [--json]
emit_record_diff.py published --inferencex-e2e DIR --srt-slurm DIR --recipe FILE --point NAME=VALUE ...
                    [--inherit-env FILE] [--cluster ID] --model-path PATH --out REF.emit.json [--plan PLAN.txt]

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

Flag order and the whole job: --canonical-flags compares every argv (the engine's and, with --whole-job, the
router's) as its leading words (up to the first "--" word) followed by its "--flag [value ...]" items (a short option
such as "-tp" starts one too) sorted by flag (CANONICAL_FLAGS_RULE; argparse reads them in any order), so a record whose flags are another order, such as a
published record, differs only where a flag or value does. --whole-job also compares, per RECORD, the router
(recipe_argv.frontend: its argv and env), the engine's own environment (recipe_argv.env) and the measured AgentX
client's environment (the selected infx-agentic client of longest duration, its whole env; REF's own such client),
with the masks applied: each as argv words added and removed or variables added, removed and changed, printed after
the clients line and in --json as "frontend_argv_changes", "frontend_env", "engine_env" and "client_env"; a
difference counts toward exit 1.

Published records (PUBLISHED_RULE): `emit_record_diff.py published --inferencex-e2e DIR --srt-slurm DIR --recipe
FILE --point NAME=VALUE ... [--inherit-env FILE] --model-path PATH --out REF.emit.json [--plan PLAN.txt]` writes the
reference record of an InferenceX single-node srt-slurm point as InferenceX ran it: DIR the inferencex-e2e directory
of the producing commit (a `git archive` extract) and the srt-slurm tree its gitlink pins, FILE the recipe (an
agentic.yaml), each --point the workflow variable the launcher reads (IMAGE, MODEL, MODEL_PREFIX, PRECISION,
FRAMEWORK, TP, EP_SIZE, DP_ATTENTION, GPU_COUNT, CONC, SPEC_DECODING, IS_AGENTIC, EVAL_ONLY, RUN_EVAL, PP_SIZE,
DCP_SIZE, PCP_SIZE, KV_OFFLOADING, TOTAL_CPU_DRAM_GB, THINKING_MODE, DURATION, RESULT_FILENAME, ROUTER_METADATA; no
default: the point is the caller's input). It binds the point with that tree's own code
(infx.srt_slurm.single_node select_recipe and runtime_arguments, infx.srt_slurm.synthetic_acceptance
build_overrides: the variant, the workload and the forced acceptance), applies the `srtctl apply --set` overrides
InferenceX's launcher passes (srun_options.container-workdir, benchmark.stream_output, the runtime arguments, the
acceptance) with srt-slurm's own srtctl.core.overrides, turns the recipe's power telemetry off (a sidecar that needs
the cluster's configuration and starts no engine, router or client process) and runs srt-slurm's mock orchestrator
(srtctl.mock.run_mock_sweep under the launch-snapshot harness tests/launch_snapshots.py, every srun call recorded).
The engine's srun call (the vLLM `vllm serve /model ...` command, whose console script is vllm.entrypoints.cli.main)
becomes recipe_argv.argv `-m vllm.entrypoints.cli.main serve PATH ...` (PATH the --model-path; the job's /model
mount), the router's (`vllm-router ...`, console script vllm_router.launch_router) recipe_argv.frontend.argv
`vllm_router.launch_router ...`, every other word as srt-slurm wrote it (its own --host, --port and --device-ids
included); each call's env is its env_to_set over --inherit-env (a file sourced as ENV_FILE_RULE sources it: srun
propagates the submitting job's environment to every step, e.g. InferenceX's benchmarks/runtime_settings.sh), and
the benchmark call's env is the record's one infx-agentic client "benchmark". --plan writes the rendered launch plan
(the harness' text: per srun call its image, mounts, env, preamble and command). It needs a Python with srt-slurm's
dependencies importable (PYTHONPATH). Compare it with --canonical-flags --whole-job.
--cluster ID (CLUSTER_RULE) names the InferenceX cluster that ran the point (configs/runners.yaml at the producing
commit, read with its own infx.clusters): its srt-slurm fabric binds the recipe's '@fabric.<name>' values (a recipe
that reads one is refused without it, e.g. ATOM's MC_GID_INDEX) and its env (mi355x-amds: MORI_RDMA_TC 104) is exported
to every step beneath --inherit-env. Every process of the job is recorded (PUBLISHED_PROCESS_RULE): a worker step's
leading `env NAME=VALUE` joins its env and `python3 -m M` is `-m M` (ATOM's engine), a frontend that is a command
(atomesh) is kept as written, and each srt-slurm service (step service_NAME, e.g. ATOM's Mooncake master and owners)
becomes recipe_argv.services[] with its env, bash_preamble and the recipe's readiness, for --processes to compare.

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
from pathlib import Path

CLIENT_ENV = ("DURATION", "AIPERF_EXTRA_INPUTS", "AIPERF_EXPERIMENTAL_FAST", "WARMUP_REQUESTS")
ENV_FILE_RULE = ("a job env file's variables: `set -a; . FILE` in `env -i PATH=/usr/bin:/bin bash --noprofile "
                 "--norc`, then `env -0`, less PWD, SHLVL, _ and PATH when it stays /usr/bin:/bin")
CLEAN_PATH = "/usr/bin:/bin"
SHELL_VARS = ("PWD", "SHLVL", "_")
PROCESS_FIELDS = {"frontend": ("pythonpath", "wait_for_engine", "port", "exec"), "service": ("ready", "log"),
                  "services": ("ready", "timeout", "preamble", "log")}
EFFECTIVE_ENV_RULE = ("the server's environment as the records define it: the <job>.env's variables (ENV_FILE_RULE), "
                      "overlaid by the record's server_env, overlaid by the recipe's recipe_argv.env (null: unset)")
CANONICAL_FLAGS_RULE = ("an argv's leading words up to its first '--' word, then its '--flag [value ...]' items (a "
                        "short option such as ATOM's '-tp', a '-' and a letter, starts an item too; a value is each "
                        "following word that starts no item) sorted by flag, stable")
SHORT_OPTION = re.compile(r"^-[A-Za-z][A-Za-z0-9_-]*$")
PUBLISHED_RULE = ("InferenceX's own binder and acceptance planner at the producing commit, srtctl's --set overrides "
                  "and srt-slurm's mock orchestrator at the pinned commit; power telemetry off; the engine's and the "
                  "router's console scripts as their modules; env_to_set over --inherit-env")
CLUSTER_RULE = ("--cluster ID: the producing commit's infx.clusters.load_clusters() record ID (configs/runners.yaml): "
                "its srt-slurm fabric binds the recipe's '@fabric.<name>' values with the commit's resolve_fabric, as "
                "single_node prepare --fabric does, and its env (fabric resolved) is exported to every srun step "
                "beneath --inherit-env (InferenceX launch policy runtime_env: the cluster's env, then the settings); "
                "Slurm's memory binding (bind_memory: srun memory options) is not applied")
PUBLISHED_PROCESS_RULE = ("each call's env is --inherit-env's (and --cluster's) environment, then its srun_export_env, "
                          "then a leading `env NAME=VALUE` of its command, then env_to_set; the engine's and the "
                          "frontend's command as the toolkit's recipes start them (`python3 -m M` as `-m M`, a console "
                          "script as its module, /model as --model-path), every other word as srt-slurm wrote it; each "
                          "srt-slurm service (step service_NAME) as recipe_argv.services[] with its command as written, "
                          "its bash_preamble, and the recipe's readiness (log:PATTERN or port:N, timeout_seconds)")
# The console scripts a published srun command starts, and the module the toolkit's recipes start them as.
CONSOLE_SCRIPTS = {"vllm": ["-m", "vllm.entrypoints.cli.main"], "vllm-router": ["vllm_router.launch_router"]}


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


def canonical_argv(words: list[str]) -> list[str]:
    """CANONICAL_FLAGS_RULE: the leading words, then the "--flag [value ...]" items sorted by flag (stable)."""
    words = list(words)
    i = 0
    while i < len(words) and not words[i].startswith("--"):
        i += 1
    head, items = words[:i], []
    while i < len(words):
        j = i + 1
        while j < len(words) and not words[j].startswith("--") and not SHORT_OPTION.match(words[j]):
            j += 1
        items.append(words[i:j])
        i = j
    items.sort(key=lambda item: item[0])
    return head + [word for item in items for word in item]


def measured_client(record: dict) -> dict | None:
    """The record's measured AgentX client: of its selected (else all) infx-agentic clients, the longest."""
    selected = record.get("selected_clients")
    agentic = [c for c in record.get("clients") or [] if isinstance(c, dict) and c.get("kind") == "infx-agentic"
               and (selected is None or c.get("name") in selected)]
    return max(agentic, key=lambda c: c.get("duration") or 0, default=None)


def mask_words(words: list[str], values: dict, masks: list[str], paths: list[tuple[re.Pattern, str]]) -> list[str]:
    """Each masked variable's value (from values) as <VAR> in every word, then each path mask."""
    for var in masks:
        value = values.get(var)
        if value:
            words = [word.replace(value, f"<{var}>") for word in words]
    return [masked(word, paths) for word in words] if paths else list(words)


def mask_env(env: dict, values: dict, masks: list[str], paths: list[tuple[re.Pattern, str]]) -> dict:
    """mask_words over every string value of env (None and other values kept)."""
    return {k: mask_words([v], values, masks, paths)[0] if isinstance(v, str) else v for k, v in env.items()}


def load(path: str, masks: list[str], paths: list[tuple[re.Pattern, str]] = (), canonical: bool = False) -> dict:
    """An emit record's argv, server_env and clients, each masked variable's value as <VAR>, then each path mask;
    with canonical, its argv (and its router's) in CANONICAL_FLAGS_RULE order. Also the router's argv and env, the
    engine's env and the measured client's whole env, masked alike (for --whole-job)."""
    try:
        with open(path, encoding="utf-8") as fh:
            record = json.load(fh)
        argv = list(record["recipe_argv"]["argv"])
        env = dict(record["server_env"])
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ValueError(f"{path}: not an emit record ({type(error).__name__}: {error})") from None
    raw = dict(env)
    argv = mask_words(argv, raw, masks, paths)
    env = mask_env(env, raw, masks, paths)
    clients = [{"name": c.get("name"),
                "env": {k: masked(c["env"][k], paths) if isinstance(c["env"][k], str) else c["env"][k]
                        for k in CLIENT_ENV if k in (c.get("env") or {})}}
               for c in record.get("clients") or []]
    recipe_env = record["recipe_argv"].get("env") or {}
    variant_id = record["recipe_argv"].get("variant_id") or ""
    frontend = record["recipe_argv"].get("frontend") or {}
    frontend_argv = mask_words(list(frontend.get("argv") or []), raw, masks, paths)
    client = measured_client(record)
    if canonical:
        argv, frontend_argv = canonical_argv(argv), canonical_argv(frontend_argv)
    return {"argv": argv, "server_env": env, "clients": clients, "raw_server_env": raw, "recipe_env": recipe_env,
            "variant_id": variant_id, "processes": processes(record["recipe_argv"], raw, masks, paths),
            "frontend_argv": frontend_argv,
            "frontend_env": mask_env(dict(frontend.get("env") or {}), raw, masks, paths),
            "engine_env": mask_env(dict(recipe_env), raw, masks, paths),
            "client_name": client.get("name") if client else None,
            "client_env": mask_env(dict(client.get("env") or {}), raw, masks, paths) if client else {}}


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


def dict_changes(ref: dict, rec: dict) -> dict:
    """Variables added, removed and changed from ref to rec."""
    return {"added": {k: rec[k] for k in sorted(set(rec) - set(ref))},
            "removed": {k: ref[k] for k in sorted(set(ref) - set(rec))},
            "changed": {k: [ref[k], rec[k]] for k in sorted(set(ref) & set(rec)) if ref[k] != rec[k]}}


def compare(ref: dict, other: dict, whole_job: bool = False) -> dict:
    words = [w for w in difflib.ndiff(ref["argv"], other["argv"]) if w[:1] in "+-"]
    names = sorted(k for k in set(ref["server_env"]) | set(other["server_env"])
                   if ref["server_env"].get(k) != other["server_env"].get(k))
    res = {"argv_changes": words, "server_env_differs": names, "clients": other["clients"],
           "same": not words and not names}
    if whole_job:
        res["frontend_argv_changes"] = [w for w in difflib.ndiff(ref["frontend_argv"], other["frontend_argv"])
                                        if w[:1] in "+-"]
        for key in ("frontend_env", "engine_env", "client_env"):
            res[key] = dict_changes(ref[key], other[key])
        res["client_names"] = [ref["client_name"], other["client_name"]]
        res["same"] = res["same"] and not res["frontend_argv_changes"] and not any(
            any(res[key].values()) for key in ("frontend_env", "engine_env", "client_env"))
    return res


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


def published_record(calls: list[dict], model_path: str, inherited: dict | None = None,
                     source: dict | None = None, services: list[dict] | None = None) -> dict:
    """PUBLISHED_RULE: an emit-record-shaped reference from a published job's srun calls (the launch-snapshot
    harness' records: step_name, env_to_set, command, and bash_preamble and srun_export_env where set): the one engine
    call (a worker step, agg_/prefill_/decode_, or a command that runs "serve"), the benchmark call (step "benchmark",
    or the rest whose command names a benchmark script), each srt-slurm service (step service_NAME) and at most one
    other call, the frontend (vllm-router, atomesh, ...). services is the bound recipe's `services` list, whose
    readiness and preamble each service's record takes (PUBLISHED_PROCESS_RULE)."""
    inherited = dict(inherited or {})
    worker = re.compile(r"^(agg|prefill|decode)_\d+_")
    engine = [c for c in calls if worker.match(str(c.get("step_name") or ""))
              or "serve" in [str(w) for w in c.get("command") or []]]
    service_calls = [c for c in calls if c not in engine and str(c.get("step_name") or "").startswith("service_")]
    bench = [c for c in calls if c not in engine and c not in service_calls
             and (c.get("step_name") == "benchmark" or any("benchmark" in str(w) for w in c.get("command") or []))]
    router = [c for c in calls if c not in engine and c not in service_calls and c not in bench]
    if len(engine) != 1 or len(router) > 1 or len(bench) != 1:
        raise ValueError(f"published job: {len(engine)} engine, {len(router)} router and {len(bench)} benchmark "
                         "srun calls (want 1, at most 1 and 1)")

    def env_of(call: dict, extra: dict | None = None) -> dict:
        return {**inherited, **{str(k): str(v) for k, v in (call.get("srun_export_env") or {}).items()},
                **(extra or {}), **{str(k): str(v) for k, v in (call.get("env_to_set") or {}).items()}}

    def as_module(command: list) -> tuple[list[str], dict]:
        """PUBLISHED_PROCESS_RULE: a leading `env NAME=VALUE...` into the env; a console script as its module
        (CONSOLE_SCRIPTS), `python3 -m MODULE` as `-m MODULE`; the job's /model mount as the model path."""
        words, env = [str(w) for w in command], {}
        if words[:1] == ["env"]:
            words = words[1:]
            while words and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=.*", words[0]):
                name, _, value = words.pop(0).partition("=")
                env[name] = value
        if words[:1] and re.fullmatch(r"python3?(\.\d+)?", words[0]) and words[1:2] == ["-m"]:
            words = words[1:]
        elif words:
            words = CONSOLE_SCRIPTS.get(words[0], words[:1]) + words[1:]
        return [model_path if w == "/model" else w for w in words], env

    argv, prefix_env = as_module(engine[0]["command"])
    frontend = None
    if router:
        fargv, fenv = as_module(router[0]["command"])
        frontend = {"argv": fargv, "env": env_of(router[0], fenv)}
    by_name = {str(svc.get("name")): svc for svc in services or [] if isinstance(svc, dict)}
    published_services = []
    for call in service_calls:
        name = str(call["step_name"])[len("service_"):]
        spec = by_name.get(name, {})
        readiness = spec.get("readiness") or {}
        ready = None
        if isinstance(readiness.get("log"), dict):
            ready = "log:" + str(readiness["log"].get("pattern"))
        elif readiness.get("port") is not None:
            port = readiness["port"]
            ready = "port:" + str(port.get("port") if isinstance(port, dict) else port)
        published_services.append({
            "name": name, "argv": [str(w) for w in call.get("command") or []], "env": env_of(call),
            "ready": ready, "timeout": readiness.get("timeout_seconds"),
            "preamble": str(call.get("bash_preamble") or spec.get("preamble") or "").strip(), "log": None})
    client = {"name": "benchmark", "kind": "infx-agentic", "env": env_of(bench[0]),
              "command": [str(w) for w in bench[0]["command"]]}
    recipe_argv = {"argv": argv, "env": env_of(engine[0], prefix_env), "frontend": frontend}
    if published_services:
        recipe_argv["services"] = published_services
    return {"schema_version": 1, "published": {**(source or {}), "rule": PUBLISHED_RULE},
            "recipe_argv": recipe_argv, "server_env": {}, "clients": [client], "selected_clients": ["benchmark"]}


def cluster_inputs(cluster_id: str) -> tuple[dict, dict]:
    """CLUSTER_RULE: (env, fabric) of InferenceX's cluster record cluster_id (configs/runners.yaml through the
    producing commit's own infx.clusters.load_clusters: its env with @fabric values resolved, and its srt-slurm
    fabric as recipes read it). Needs the producing commit's infx importable."""
    from infx.clusters import load_clusters
    from infx.clusters.slurm import slurm_settings

    clusters = load_clusters()
    if cluster_id not in clusters:
        raise ValueError(f"--cluster {cluster_id}: not a cluster of configs/runners.yaml ({', '.join(sorted(clusters))})")
    cluster = clusters[cluster_id]
    srt = slurm_settings(cluster).srt_slurm
    return dict(cluster.env), (srt.fabric.rendered() if srt is not None else {})


def fabric_resolver():
    """The producing commit's resolve_fabric (infx.core.cluster, or infx.srt_slurm.workload before it moved)."""
    try:
        from infx.core.cluster import resolve_fabric
    except ImportError:
        from infx.srt_slurm.workload import resolve_fabric
    return resolve_fabric


def render_published(inferencex_e2e: Path, srt_slurm: Path, recipe: Path, point: dict,
                     cluster: str | None = None) -> dict:
    """PUBLISHED_RULE's binding and mock launch: {"selected", "overrides", "bound", "calls", "plan", "exit_code",
    "cluster_env"}. Imports InferenceX's infx (from inferencex_e2e) and srt-slurm's srtctl (srt_slurm/src) and its
    launch-snapshot harness (srt_slurm/tests); sets the point's variables in this process' environment. With cluster
    (CLUSTER_RULE) the recipe's @fabric values are that cluster's, as `single_node prepare --fabric` binds them, and
    "cluster_env" is its env; without it a recipe that reads one is refused."""
    import contextlib
    import copy
    import logging
    import tempfile
    from unittest.mock import patch

    import yaml

    sys.path[:0] = [str(inferencex_e2e), str(srt_slurm / "src"), str(srt_slurm)]
    os.environ.update(point)
    from infx.srt_slurm import single_node, synthetic_acceptance
    from srtctl.core.config import load_config
    from srtctl.core.overrides import apply_overrides_to_recipe, parse_overrides
    from srtctl.mock import MockOptions, run_mock_sweep
    from tests import launch_snapshots

    selected, recipe_doc = single_node.select_recipe(str(recipe), point, root=inferencex_e2e)
    cluster_env: dict = {}
    if cluster is not None:
        cluster_env, fabric = cluster_inputs(cluster)
        recipe_doc = fabric_resolver()(recipe_doc, fabric)
    elif "@fabric." in json.dumps(recipe_doc):
        raise ValueError("the recipe reads '@fabric.<name>' values: name the cluster that ran it (--cluster)")
    args = [*single_node.runtime_arguments(str(recipe), point),
            *synthetic_acceptance.build_overrides(recipe_doc, point["FRAMEWORK"], point)]
    sets = ['srun_options.container-workdir="/infmax-workspace"', "benchmark.stream_output=true"]
    sets += [word for i, word in enumerate(args) if i and args[i - 1] == "--set"]
    unsets = [word for i, word in enumerate(args) if i and args[i - 1] == "--unset"]
    bound = copy.deepcopy(recipe_doc)
    applied = apply_overrides_to_recipe(bound, parse_overrides(sets, unsets))
    if isinstance(bound.get("telemetry"), dict):
        bound["telemetry"]["enabled"] = False
    calls: list[dict] = []
    logging.disable(logging.CRITICAL)
    with tempfile.TemporaryDirectory(prefix="published-") as tmp:
        tmp_path = Path(tmp).resolve()
        config = tmp_path / "recipe.yaml"
        config.write_text(yaml.safe_dump(bound, sort_keys=False))
        model_dir, container = tmp_path / "model", tmp_path / "container.sqsh"
        model_dir.mkdir()
        container.touch()
        prior = Path.cwd()
        os.chdir(tmp_path)
        try:
            with launch_snapshots._isolated_cluster(model_dir, container), patch(
                    "srtctl.core.power.session.PowerTelemetrySession.start_and_wait_for_readiness",
                    return_value=True), contextlib.redirect_stdout(sys.stderr):
                load_config(config)
                options = MockOptions(child_duration_s=0.0, phase_pause_s=0.0, nodelist=("node-01",),
                                      on_srun=calls.append, end_manual_hold=True)
                code = run_mock_sweep(config_path=config, output_dir=tmp_path / "output", job_id="4242",
                                      options=options)
        finally:
            os.chdir(prior)
        plan = launch_snapshots._normalize("\n\n".join(launch_snapshots._render_call(c) for c in calls), {
            str(model_dir): "<model>", str(container): "<container>", str(tmp_path / "output"): "<output>",
            str(tmp_path): "<tmp>", str(srt_slurm.resolve()): "<srt-slurm>"})
    calls = [{"step_name": c.get("step_name"), "env_to_set": dict(c.get("env_to_set") or {}),
              "command": [str(w) for w in c.get("command") or []],
              **{k: c[k] for k in ("bash_preamble", "srun_export_env") if c.get(k)}} for c in calls]
    return {"selected": selected, "overrides": applied, "bound": bound, "calls": calls, "plan": plan,
            "exit_code": code, "cluster_env": cluster_env}


def published_main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="emit_record_diff.py published",
                                 description="write a published srt-slurm point's reference record (PUBLISHED_RULE)")
    ap.add_argument("--inferencex-e2e", type=Path, required=True)
    ap.add_argument("--srt-slurm", type=Path, required=True)
    ap.add_argument("--recipe", type=Path, required=True)
    ap.add_argument("--point", action="append", default=[], metavar="NAME=VALUE", required=True)
    ap.add_argument("--inherit-env", metavar="FILE")
    ap.add_argument("--cluster", metavar="ID",
                    help="the InferenceX cluster that ran the point (configs/runners.yaml clusters.ID): its @fabric "
                         "values bind the recipe and its env joins the inherited environment (CLUSTER_RULE)")
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--plan", type=Path)
    a = ap.parse_args(argv)
    point = {}
    for item in a.point:
        name, sep, value = item.partition("=")
        if not sep or not name:
            ap.error(f"--point {item!r} is not NAME=VALUE")
        point[name] = value
    try:
        inherited = source_env(a.inherit_env, []) if a.inherit_env else {}
        done = render_published(a.inferencex_e2e.resolve(), a.srt_slurm.resolve(), a.recipe.resolve(), point,
                                a.cluster)
        if done["exit_code"] != 0:
            raise ValueError(f"srt-slurm's mock orchestrator exited {done['exit_code']}")
        inherited = {**done["cluster_env"], **inherited}  # InferenceX's runtime_env: the cluster's env, then settings
        source = {"selected": os.path.relpath(done["selected"], a.inferencex_e2e.resolve()),
                  "overrides": done["overrides"], "point": point, "inherit_env": a.inherit_env}
        if a.cluster is not None:
            source["cluster"] = {"id": a.cluster, "env": done["cluster_env"]}
        record = published_record(done["calls"], a.model_path, inherited, source, done["bound"].get("services"))
    except (ValueError, KeyError) as error:
        print(f"emit_record_diff.py published: {error}", file=sys.stderr)
        return 2
    a.out.write_text(json.dumps(record, indent=1) + "\n")
    if a.plan:
        a.plan.write_text(done["plan"] + "\n")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["published"]:
        return published_main(argv[1:])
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
    ap.add_argument("--canonical-flags", action="store_true",
                    help="compare argv with its flags sorted (CANONICAL_FLAGS_RULE)")
    ap.add_argument("--whole-job", action="store_true",
                    help="also compare the router's argv and env, the engine's env and the measured client's env")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    try:
        paths = path_masks(a.mask_path, a.mask_re)
        ref = load(a.ref, a.mask_env, paths, a.canonical_flags)
        loaded = {path: load(path, a.mask_env, paths, a.canonical_flags) for path in a.record}
        results = {path: compare(ref, rec, a.whole_job) for path, rec in loaded.items()}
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
            if "frontend_argv_changes" in res:
                print("  router argv changes:", res["frontend_argv_changes"] or "none")
                print_env_diff(res["frontend_env"], "  router env")
                print_env_diff(res["engine_env"], "  engine env (recipe_argv.env)")
                print_env_diff(res["client_env"], "  measured client env (%s -> %s)" % tuple(res["client_names"]))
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
