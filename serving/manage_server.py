#!/usr/bin/env python3
"""Start and stop an inference server through a provenance-bound process group.

start waits for the GPU set to be idle (KFD owners and, with --host-lock, a host-wide flock),
runs the command file in its own session with GPU_IDS and HIP_VISIBLE_DEVICES set, and records
the process identity in the state file. stop signals only that recorded group and records when and
why. guard blocks until a deadline and then stops the server if it is still the one started; run
it in the background as a safety net for unattended work. run = start, then each --client-command
in order (own session, logs in --run-dir), then stop on every exit path (success, client failure,
--deadline-utc, SIGINT/SIGTERM, the server's death: status server-died; with --stall-seconds S, no server log
growth for S s while a client runs, MemoryWatchdog: lines not counted, 45 s after a device-fault line: status
server-stalled), check the server group is empty
and write --run-dir/run.json.
run --measure NAME=CMD is a measured client: measurement_record begin, gpu_admission window start
(the server's process group as own), CMD, window stop, measurement_record finish --admission; its
files are in --run-dir/measure/NAME. A matrix client (a benchmark.json among its --measure-result files)
is judged over its measured ladders (gpu_admission.span_verdict, MEASURED_SPAN_RULE:
measure/NAME/admission-measured/verdict.json, the whole window's verdict kept in admission/). With
--load-window, a start whose load window is not admissible only through sampler gaps with no foreign
process is kept (not retried); every measured client gets a point verdict
(measure/NAME/point-verdict.json, gpu_admission.point_verdict: load window, tolerated gaps, the KV pool against
the --kv-table value for --kv-layout, --start-method and the TokenSpeed commit, the measurement window), passed
to measurement_record finish --point-verdict and listed in run.json "points". A run with --load-window into a
--run-dir that holds an earlier run's load windows first renames them to load-window.run-<UTC>[.attempt-N]
(LOAD_WINDOW_EARLIER_RUN_RULE, run.json load_window_earlier_run). run --config FILE expands a serving configuration
(config/serving/<model>/*.json: layout recipe + recipe_env variant, server settings, clients; a matrix
client with workload "model" takes the model configuration's canonical workload, random-token prompts
by default) into run options (--client-command / --measure steps given beside it run after the
configuration's clients, on the same load, their --measure-tool / --measure-result beside the configuration's
own); run --require-tokenspeed-commit SHA / --require-clean-tokenspeed
refuse to start (status tokenspeed-source-refused, nothing started) unless --tokenspeed-source is at SHA / has no
change, recorded in run.json tokenspeed_source_check (with --config they are passed into the run, so an emitted
job checks when it executes), and unless the server imports that checkout's tokenspeed and compiled packages built
from it (TREE_CHECK_RULE, run.json tokenspeed_tree_check); with --emit-job JOB it writes the gpu-queue job that checks the client prerequisites
and runs it, and runs nothing. infx-acceptance --result-dir DIR --engine ENGINE --output FILE writes the
acceptance length an infx-agentic point achieved (InferenceX's reader over AIPerf's server_metrics_export.json), with
each scraped endpoint's counts and the engine's own (ACCEPTANCE_ENDPOINT_RULE).
gsm8k-dataset-pin --revision R --output FILE pins a gsm8k client's dataset at R in the Hugging Face cache in use
(GSM8K_PIN_RULE). tree-check --tokenspeed-source TREE --require-tokenspeed-commit SHA [--require-clean-tokenspeed]
[--pythonpath P] [--ts-bin TS] runs run's TokenSpeed source and tree checks alone, before any lease (TREE_CHECK_CLI_RULE):
the verdict, its reasons and each check's record as JSON, exit 0 accepted, 1 refused. host-memory-check --emit-json FILE
[--gpus 0,...,7] [--scope gpu-node|host] runs start's host-memory check (HOST_MEMORY_RULE) of an emitted job's recipe
record on this host now, before any lease (HOST_MEMORY_CHECK_CLI_RULE): the need, every NUMA node's memory, the GPUs'
nodes and the check as JSON, exit 76 (HOST_MEMORY_EXIT_STATUS) when refused, else 0.

Toolkit port (jerryyin/scripts serving/manage_server.py) of lightseekorg/amd-tracking
skills/inference_engine/benchmark/scripts/manage_server.py at 312e8f3099daeebd3105280acee3369d1f104b16, the
owner of server start/stop and of the serving job. Its differences from that file:
- AMD_TRACKING_ROOT (required) names the amd-tracking checkout whose measurement_record.py,
  run_evalscope_matrix.py (and its EvalScope lock), prepare_token_corpus.py and config/{models,kv-capacity} it
  uses; only a copy in amd-tracking's own place (skills/inference_engine/benchmark/scripts/) defaults to the
  checkout holding it. An emitted job exports the value it was emitted with. The subcommands that read nothing of
  it, infx-dataset-pin, gsm8k-dataset-pin, client-venv-check, tree-check and host-memory-check
  (AMD_TRACKING_FREE_COMMANDS), run without it.
- GPU admission is the toolkit's port beside this file (serving/gpu_admission.py, whose drm-vram-importer
  attribution counts our own UMBP KV-offload server as ours); a copy in amd-tracking's own place keeps
  amd-tracking's apps/shared/gpu_admission.py.
- run --config --recipe-root DIR: the configuration's recipe is DIR/<model>/<recipe> (default amd-tracking's
  apps/inference_engine_benchmark/recipes), e.g. this directory's recipes/ for the reference engines'
  (vLLM, SGLang) recipes. Measured tools: the recipe, its siblings DIR/<model>/*-common.sh (a reference-engine
  recipe's without TokenSpeed's tokenspeed-*-common.sh), a DIR/*-common.sh the recipe itself sources (`/../NAME`)
  and the *.py of each directory its record's engine_pythonpath names (vLLM's RECIPE_STEP_RECORD hook).
- Reference-engine recipes: a recipe whose --print-argv record names an "engine" other than tokenspeed
  (recipes/reference-recipe-common.sh) starts no `ts`, so its emitted job does not require TS_BIN; its
  "metrics_url" is the engine's Prometheus endpoint of the infx-agentic clients (AIPERF_SERVER_METRICS_URLS)
  and an infx-agentic client's framework must be that engine; AIPERF_REQUIRED_SERVER_METRIC_PREFIX is
  "<framework>:".
- With --config, the toolkit checkout holding this file is a measured repository (--measure-repo
  serving-tools=...) beside amd-tracking.
- run.json tokenspeed_build: what the installed compiled TokenSpeed packages were built from, read from the
  tokenspeed-build.json that the toolkit's tokenspeed/install.sh writes into the purelib of TS_BIN's interpreter
  (PROF_WRAP_BIN's when TS_BIN is the profiling wrapper profiling/prof.sh: tokenspeed_launcher).
- Host memory (HOST_MEMORY_RULE): every start records the server's host-memory need per rank (--host-memory-need-bytes,
  a configuration's server.host_memory_need_bytes, or derived from the recipe record), every host NUMA node's memory,
  each leased GPU's NUMA node and the server's time zone (server.json and run.json host_memory, server_time_zone); a
  start whose GPUs' nodes cannot hold the need, or (TokenSpeed's shared Engram layout over several ranks) whose shared
  table files no directory has room for, is refused before the spawn (host-memory-refused), a load that stalls
  under host-memory pressure is stopped (host-memory-stalled); both exit with HOST_MEMORY_EXIT_STATUS (76) for the
  caller to re-queue. A load that stalls because the server crashed (its stderr log gained a Python traceback since
  the spawn) is a failed start instead (status failed, error "server died during startup: <exception line>", exit 1),
  never re-queued.
- Readiness timeout (STARTUP_TIMEOUT_RULE): a server not ready by --timeout-seconds is stopped and the start ends as
  status startup-timeout (server.json and run.json), error "server health check timed out: <URL>"; a stop of that
  server that fails (its group outlives SIGKILL, e.g. a rocprofv3 finalization) is recorded beside it (server.json
  startup_stop_error, run.json startup_stop), never in its place, and run's own stop tries the group again.
- Group sweep (GROUP_SWEEP_RULE): after the server's stop (stop --execute, and run's stop on every exit path), a
  process group of the server that still holds a live member once the stop's grace (max(10 s, the grace)) has passed
  gets SIGTERM, GROUP_SWEEP_GRACE_SECONDS (10) later SIGKILL; the survivors (pid, parent, state, command line) before
  the signals and whatever is left after them are recorded as group_sweep in the stop's result and in run.json's stop
  record (dsv41-mi355-dep8-catch-up-vllm r2-trace: eight `cpuinfo.py --json` probes of the vLLM runtime, each with a
  multiprocessing forkserver child, outlived a vLLM server's stop by 3.4 h).
- run --config --client-duration NAME=SECONDS runs the configured infx-agentic client NAME with an AgentX profile of
  SECONDS (its DURATION) in place of the configured one, e.g. the 1200 s probe of serving/agentx_probe.py; the emitted
  record names it (client_duration_overrides) and the job header's clients line says it.
- run --config --client-eval-batch-size NAME=N runs the configured gsm8k client NAME with EvalScope's
  --eval-batch-size N (its concurrency) in place of the eval configuration's (GSM8K_BATCH_RULE), e.g. a GSM8K start
  whose first prompt rounds must reach a change's rows (dsv41-mi355-dep8-catch-up-vllm r3-h8: 8,192 rows a rank need
  about 36 four-shot questions a rank in one round, the configuration's 32 reach about 2,500); the emitted record names
  it (client_eval_batch_size_overrides, the client's eval_batch_size) and the job header's clients line says it.
- run --config --client-fast-warmup NAME runs the configured infx-agentic client NAME in InferenceX's fast mode
  (INFX_FAST_WARMUP: AIPERF_EXPERIMENTAL_FAST=1, which InferenceX turns into a 1200 s profile and one warmup request
  per lane) as the measured client NAME-fast-warmup (FAST_WARMUP_SUFFIX), so its aggregate, measurement record and
  point verdict never carry the name of a full InferenceX point; the emitted record names it (client_fast_warmup),
  the job header's clients line says it, and run --fast-warmup-measure NAME-fast-warmup records it in run.json
  (fast_warmup, and "warmup" in the point's entry of "points"). A configuration's client env may not set
  AIPERF_EXPERIMENTAL_FAST: the fast mode is this option, so it is always labelled.
- run --config --client-warmup-requests NAME=N runs the configured infx-agentic client NAME with N (1-9) AgentX warmup
  requests per lane in place of the agentx preset's 10, through InferenceX's unpatched client (WARMUP_REQUESTS:
  AIPERF_EXTRA_INPUTS '<the client's own words, else ignore_eos:true> --warmup-requests-per-lane N',
  AIPERF_EXPERIMENTAL_FAST=0), as the measured client NAME-warmup-N; it composes with --client-duration NAME=D and is
  refused with --client-fast-warmup NAME. The emitted record names it (client_warmup_requests), the job header's
  clients line says it, and run --warmup-requests-measure NAME-warmup-N=N records it in run.json (warmup_requests,
  and "warmup" "per-lane-N" in the point's entry of "points"). A configuration's client env may not put an agentx
  option (a "--" word) in AIPERF_EXTRA_INPUTS: a warmup change is this option, so it is always labelled.
- Client kind aiperf-dataset (AIPERF_DATASET_RULE): AIPerf on a dataset file (input_file, its SHA-256 input_sha256
  checked before AIPerf starts, dataset_type multi_turn or single_turn) at one concurrency, with infx-agentic's
  artifacts, server metrics, acceptance and warmup (warmup_requests_per_lane x concurrency) plumbing: the drift
  check's WildChat-1M traffic. An infx-agentic client's agentx_args (AGENTX_ARGS_RULE) are appended to InferenceX's
  `agentx profile` through a wrapper, InferenceX unchanged (the drift check's --prompt-corpus sonnet fallback), and
  recorded in run.json.
- run --config --add-client FILE (ADD_CLIENT_RULE) adds FILE's client entries after the configuration's own, checked as
  a configuration's clients are, so a serving configuration that has no such client (the C=1024 AgentX configuration
  and the drift check's aiperf-dataset client) serves one without a second copy of the configuration; the emitted
  record's added_clients names each FILE, its SHA-256 and its entries, and the job header's clients line says it.
- run --client-max-seconds NAME=S (CLIENT_MAX_SECONDS_RULE) stops the measured client NAME, exactly its own process
  group, S seconds after it starts, and goes on to the next client: the client's record says stopped
  "client-max-seconds", run.json client_max_seconds lists it, and its point is labelled a cut screen ("cut", never
  admissible), so a short look at one client no longer needs --deadline-utc, which skips every later client. With
  --config, NAME is a configured client (after --client-fast-warmup / --client-warmup-requests, its measured name);
  the emitted record names it (client_max_seconds) and the job header's clients line says it.
- run --otlp-sink HOST:PORT (OTLP_SINK_RULE) runs the job's trace receiver, serving/otlp_sink.py, in its own
  process group from before the server's start to after its stop, its spans in the run directory's
  otlp-traces.jsonl (OTLP_SINK_FILES); run --config --otlp-sink puts it on 127.0.0.1:<server port + 4> and gives the
  recipe RECIPE_OTLP_TRACES_ENDPOINT (the toolkit's TokenSpeed recipes; a recipe whose record does not name the
  endpoint is refused).
- GSM8K offline (GSM8K_PIN_RULE): a gsm8k client whose eval command reads gsm8k from the Hugging Face hub first runs
  gsm8k-dataset-pin --revision R --output <client>/<client>.dataset.json in the EvalScope venv's python with the
  client's RUNNER_TEMP and HF_HOME: it pins openai/gsm8k at R in that cache (the hub snapshot with `main` pointed at R,
  infx-dataset-pin's machinery, and the datasets library's cache of the `main` configuration's test and train splits,
  which is all EvalScope's datasets.load_dataset reads offline), going to the Hub only when an offline check of the
  cache refuses, and refusing a cache whose `main`, or whose datasets cache, holds another commit; then EvalScope runs
  with HF_HUB_OFFLINE=1. The emitted record names the pin record (the client's dataset_pin).
- stop waits (--vram-release-seconds, 60 s) after the group is gone until none of its KFD processes holds VRAM on the
  server's GPUs (vram_release in server.json and the stop result).
- Lease grace (LEASE_GRACE_RULE): under gpu-lease (GPU_LEASE_GRACE_FILE), a client of run with a deadline or a stall
  watchdog touches the grace file every LEASE_GRACE_REFRESH_SECONDS while it runs, so a client post-processing after
  its profile with the server idle is not stopped by the lease's idle watchdog (the client's lease_grace record).
- run --server-profile A,B [--server-profile-dir DIR] (SERVER_PROFILE_RULE) frames each measured client's admission
  window with a server profile: POST /start_profile {"activities": [A, B], "output_dir": DIR/<measure name>} once the
  window is open, before the client, and POST /stop_profile after the client on every exit (success, failure,
  deadline, signal, the server's death), before the window stops; e.g. EXPERT_LOAD on a TokenSpeed server started
  with RECIPE_EXPERT_LOAD_RECORD=on records the expert load over a real AgentX hour. The calls are
  serving/server_profile.py's (step_proxy.py drive --profile-activities posts the same); both calls and their times are
  in the client's server_profile record and run.json server_profile; with --config they reach the emitted job.
- Traced stop (TRACED_STOP_RULE): when the server runs under rocprofv3 (TS_BIN is profiling/prof.sh with
  PROF_TRACE_OUT), run's stop and stop --trace-dir DIR first stop the ranks
  (--trace-rank-pattern, default (^|\\s)tokenspeed::scheduler, matched on the cmdline of the group's processes) and wait
  until each has exited, at most --trace-stop-wait-seconds (120), before the group stop above (SIGINT, SIGTERM,
  SIGKILL). rocprofv3 writes a rank's DIR/<pid>_kernel_trace.csv when that process finalizes: at its normal exit, or
  with rocprofv3's signal handlers on, on SIGINT, SIGTERM, SIGQUIT or SIGABRT; a TokenSpeed started with
  --disable-signal-handlers true writes it only at its normal exit. A group SIGINT also reaches
  TokenSpeed's launcher, which SIGKILLs the schedulers still running 30 s later (_SCHEDULER_EXIT_GRACE_S) and with
  them their traces: so the ranks get SIGINT alone, and each rank still alive without its trace
  file --trace-straggler-seconds (60) later gets --trace-straggler-signals (TERM,INT) one by one,
  --trace-straggler-interval (10) s apart. The stop result's traced_stop records per rank its pid, cmdline,
  seconds to exit, signals and whether its CSV was written (exists and not empty). In PROF_TRACE_PAIRED=1 mode,
  RocPD file activity protects a finalizing rank. Its database still needs validation after shutdown.
  --trace-stop-wait-seconds 0 stops as before.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import hashlib
import importlib.util
import json
import os
import re
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path



# Where amd-tracking keeps this file; a copy there uses the checkout holding it.
AMD_TRACKING_PLACE = ("skills", "inference_engine", "benchmark", "scripts")
# The subcommands that read nothing of amd-tracking (a dataset pin, the client venv check): run as this script's first
# argument they need no AMD_TRACKING_ROOT. Unset, the root they are given is AMD_TRACKING_UNSET, a path nothing is
# at, so a use of it fails naming it.
AMD_TRACKING_FREE_COMMANDS = ("infx-dataset-pin", "gsm8k-dataset-pin", "client-venv-check", "tree-check",
                              "host-memory-check")
AMD_TRACKING_UNSET = Path("/AMD_TRACKING_ROOT-unset")


def amd_tracking_root(argv: list[str] | None = None) -> Path:
    """The amd-tracking checkout this script uses: AMD_TRACKING_ROOT, required unless this file is in
    amd-tracking's own place (AMD_TRACKING_PLACE), where it is the checkout holding the file, or argv (the script's
    arguments; None when imported) starts with one of AMD_TRACKING_FREE_COMMANDS, where it is AMD_TRACKING_UNSET."""
    configured = os.environ.get("AMD_TRACKING_ROOT")
    here = Path(__file__).resolve().parent
    if configured:
        root = Path(configured).resolve()
    elif here.parts[-len(AMD_TRACKING_PLACE):] == AMD_TRACKING_PLACE:
        root = here.parents[len(AMD_TRACKING_PLACE) - 1]
    elif argv and argv[0] in AMD_TRACKING_FREE_COMMANDS:
        return AMD_TRACKING_UNSET
    else:
        raise SystemExit(
            "manage_server.py: set AMD_TRACKING_ROOT to the amd-tracking checkout it uses "
            "(apps/shared/gpu_admission.py, measurement_record.py, the EvalScope matrix, config/); every command "
            f"but {', '.join(AMD_TRACKING_FREE_COMMANDS)} needs it, --help and run --print-argv included"
        )
    if not (root / "apps/shared/gpu_admission.py").is_file():
        raise SystemExit(
            f"manage_server.py: {root} is not an amd-tracking checkout (apps/shared/gpu_admission.py); "
            "set AMD_TRACKING_ROOT"
        )
    return root


REPOSITORY_ROOT = amd_tracking_root(sys.argv[1:] if __name__ == "__main__" else None)
# The checkout holding this file when it is not amd-tracking itself (the toolkit port), else None.
SERVING_TOOLS_ROOT = (
    None if Path(__file__).resolve().is_relative_to(REPOSITORY_ROOT) else Path(__file__).resolve().parent
)
AMD_SCRIPTS_DIR = REPOSITORY_ROOT / "skills/inference_engine/benchmark/scripts"
# GPU admission: the toolkit's port beside this file (serving/gpu_admission.py, whose attribution counts our own
# UMBP server as ours); a copy in amd-tracking's own place keeps amd-tracking's apps/shared/gpu_admission.py.
GPU_ADMISSION_PATH = (
    REPOSITORY_ROOT / "apps/shared/gpu_admission.py"
    if SERVING_TOOLS_ROOT is None
    else SERVING_TOOLS_ROOT / "gpu_admission.py"
)
APP_DIR = REPOSITORY_ROOT / "apps/inference_engine_benchmark"
MATRIX_PATH = AMD_SCRIPTS_DIR / "run_evalscope_matrix.py"
# The job's OTLP/HTTP trace receiver (run --otlp-sink, OTLP_SINK_RULE): the toolkit's serving/otlp_sink.py beside this
# file, on 127.0.0.1:<server port + OTLP_SINK_PORT_OFFSET> with --config (the recipes' block: +1 metrics or engine, +2
# router metrics, +3 SGLang NCCL), its spans in the run directory's OTLP_SINK_FILES.
OTLP_SINK_PATH = Path(__file__).resolve().parent / "otlp_sink.py"
# run --server-profile (SERVER_PROFILE_RULE): the control calls' one owner beside this file, loaded when the option is
# given (a copy of this file in amd-tracking's place has none and never needs it).
SERVER_PROFILE_PATH = Path(__file__).resolve().parent / "server_profile.py"
SERVER_PROFILE_DIR = "server-profile"  # the default --server-profile-dir, below --run-dir
SERVER_PROFILE_RULE = (
    "run --server-profile A,B: for each measured client, POST /start_profile {activities, output_dir: "
    "<server-profile-dir>/<measure>} after its admission window opens and before the client starts (a start that is "
    "not ok skips the client: rc None, skipped server-profile-start-failed), POST /stop_profile after the "
    "client on every exit path, before the window stops (a stop that is not ok is recorded as such); ok is "
    "serving/server_profile.py's call_ok: HTTP 200, or an attention-DP gateway's 206 partial success whose failures "
    "are all the call already done on every rank (its PARTIAL_RULE). With "
    "--server-profile-phase profiling the calls frame AIPerf's profiling phase instead of the whole client (its "
    "warm-up was 31 % of a recorded hour): /start_profile once the client's aiperf.log "
    "(RUN_DIR/<measure>/result/aiperf_artifacts/logs/aiperf.log) has 'Phase profiling (profiling) started', "
    "/stop_profile once it has 'Phase profiling (profiling) complete' or the client ends (a phase that never "
    "starts gives no profile, recorded with phase_started false). Only lines this client writes count: an aiperf.log "
    "already there when the watch starts (a resumed start's run directory, to which AIPerf appends) is read from its "
    "end at that time, unless the client replaces or truncates it (another inode, a smaller size or other first "
    "bytes), which is read whole; the bytes skipped are recorded as aiperf_log_skipped_bytes"
)
SERVER_PROFILE_PHASE_LINES = ("Phase profiling (profiling) started", "Phase profiling (profiling) complete")
SERVER_PROFILE_PHASE_POLL_SECONDS = 0.5
OTLP_SINK_PORT_OFFSET = 4
OTLP_SINK_FILES = {"spans": "otlp-traces.jsonl", "stats": "otlp-sink.json", "log": "otlp-sink.log"}
OTLP_SINK_RULE = ("run --otlp-sink HOST:PORT starts serving/otlp_sink.py in its own process group before the server "
                  "(run.json otlp_sink: its group, endpoint and files) and stops it (SIGTERM, then SIGKILL after "
                  "10 s) after the server's stop on every exit path; with --config it is 127.0.0.1:<server port + "
                  f"{OTLP_SINK_PORT_OFFSET}> and the recipe gets RECIPE_OTLP_TRACES_ENDPOINT=http://HOST:PORT/v1/traces")
MEASUREMENT_RECORD = REPOSITORY_ROOT / "apps/shared/measurement_record.py"
# `uv pip freeze` of the EvalScope client venv (EvalScope 1.11.1) that serving jobs check or build.
EVALSCOPE_LOCK_PATH = AMD_SCRIPTS_DIR / "evalscope-requirements.lock.txt"
CORPUS_PATH = (
    REPOSITORY_ROOT / "skills/inference_engine/retained-kv/scripts/prepare_token_corpus.py"
)


def load_gpu_admission():
    spec = importlib.util.spec_from_file_location("gpu_admission", GPU_ADMISSION_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load GPU admission helper: {GPU_ADMISSION_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GPU_ADMISSION = load_gpu_admission()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    start = subparsers.add_parser("start")
    add_start_arguments(start)
    run = subparsers.add_parser(
        "run", help="start, run client commands against the server, always stop (one job)"
    )
    add_start_arguments(run, required=False)
    run.add_argument("--run-dir", type=Path)
    run.add_argument(
        "--client-command",
        action=StepAction,
        dest="steps",
        default=[],
        help="shell command run with bash -c after readiness, in order (repeatable); "
        "SERVER_BASE_URL, MANAGE_SERVER_STATE_FILE, MANAGE_SERVER_PGID (server group) and MANAGE_SERVER_GPUS are exported",
    )
    run.add_argument(
        "--measure",
        action=StepAction,
        dest="steps",
        metavar="NAME=COMMAND",
        help="measured client, in order with --client-command: own admissibility window "
        "(gpu_admission.py window, server group as own) and measurement record",
    )
    run.add_argument(
        "--server-env",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="variable for the server command only (recipe variant, MODEL_PATH, SERVER_PORT); with --config "
        "only a variable the configuration names in host_server_env (a host path such as TOKENIZER_PATH)",
    )
    measure = run.add_argument_group("measured clients (--measure)")
    measure.add_argument(
        "--measurement-record",
        type=Path,
        default=MEASUREMENT_RECORD,
        help="provenance recorder (default: apps/shared/measurement_record.py)",
    )
    measure.add_argument("--measure-repo", action="append", default=[], metavar="NAME=PATH")
    measure.add_argument("--measure-tool", action="append", default=[], metavar="PATH")
    measure.add_argument(
        "--measure-result",
        action="append",
        default=[],
        metavar="NAME=GLOB",
        help="files of measured client NAME added to its record as results (glob, ** allowed)",
    )
    measure.add_argument("--measure-note", default="")
    measure.add_argument(
        "--fast-warmup-measure",
        action="append",
        default=[],
        metavar="NAME",
        help="measured client NAME runs InferenceX's fast mode (INFX_FAST_WARMUP; run --config "
        "--client-fast-warmup passes it): run.json fast_warmup lists it and its entry of \"points\" says "
        f"warmup {FAST_WARMUP_LABEL!r} (repeatable; NAME is a --measure name)",
    )
    measure.add_argument(
        "--warmup-requests-measure",
        action="append",
        default=[],
        metavar="NAME=N",
        help="measured client NAME runs the agentx preset with N warmup requests per lane (WARMUP_REQUESTS; run "
        "--config --client-warmup-requests passes it): run.json warmup_requests lists it and its entry of \"points\" "
        "says warmup 'per-lane-N' (repeatable; NAME is a --measure name, N in 1-9)",
    )
    measure.add_argument(
        "--client-max-seconds",
        action="append",
        default=[],
        metavar="NAME=S",
        help="stop the measured client NAME (its own process group only) S seconds after it starts and go on to the "
        "next client (CLIENT_MAX_SECONDS_RULE): its record says stopped client-max-seconds, run.json "
        "client_max_seconds lists it and its point is a cut screen, never admissible (repeatable; NAME is a "
        "--measure name, with --config a configured client; S > 0)",
    )
    measure.add_argument("--window-interval", type=float, default=0.5)
    measure.add_argument(
        "--window-gpu-count", type=int, help="GPUs on the host (default --gpu-count)"
    )
    measure.add_argument(
        "--drm-root", type=Path, help="DRM root of the window (default /sys/class/drm)"
    )
    measure.add_argument(
        "--gpu-attribution",
        choices=("drm-vram", "placement"),
        help="how every admission window attributes KFD PIDs to the server (gpu_admission.ATTRIBUTION_MODES; "
        "default drm-vram; a configuration's server.gpu_attribution): placement (gpu_admission.PLACEMENT_RULE) "
        "for a PID-namespaced container run alone on all GPUs of the host, which also records the KFD owners "
        "left after the stop in run.json after_stop and makes every point inadmissible when one is left",
    )
    load = run.add_argument_group("server load (admissibility and KV capacity)")
    load.add_argument(
        "--load-window",
        action="store_true",
        help="open an admissibility window at the server's spawn (server group as own) and stop it at readiness; "
        "its verdict is recorded in run.json and embedded in every measured client's record (finish --load-admission), "
        "so a foreign arrival during the load makes every record of this server not admissible",
    )
    load.add_argument(
        "--attention-dp",
        type=int,
        default=1,
        help="attention data-parallel size of the server (one KV pool per DP rank) for the capacity total",
    )
    load.add_argument(
        "--min-token-capacity",
        type=int,
        help="after readiness, stop the run with status capacity-below-minimum (or capacity-unknown) "
        "before any client when the smallest per-rank KV token_capacity in the server log is below this",
    )
    load.add_argument(
        "--kv-table",
        type=Path,
        help="kv-capacity table (config/kv-capacity/<model>.json; --config sets it): the expected KV pool per "
        "layout, start method and TokenSpeed commit for the load-window rule's condition (2)",
    )
    load.add_argument("--kv-layout", help="layout key of the kv-capacity table (--config sets it)")
    load.add_argument(
        "--kv-engine",
        help="the server's engine when not TokenSpeed (--config sets it from the recipe record's engine): a "
        "reference engine's start without an expected KV pool in the table is not-applicable "
        "(gpu_admission KV_REFERENCE_RULE)",
    )
    load.add_argument(
        "--start-method",
        choices=("auto", "unguarded", "guarded"),
        default="auto",
        help="how the server was started, for the expected KV pool: guarded = under board/memgate "
        "(auto: guarded when GPU_HOLD_GATE is set in the server environment)",
    )
    load.add_argument(
        "--tokenspeed-commit",
        help="TokenSpeed commit the server runs (default: the tokenspeed_head --record, as --config records it)",
    )
    load.add_argument(
        "--require-tokenspeed-commit",
        metavar="SHA",
        help="refuse to start (status tokenspeed-source-refused) unless --tokenspeed-source is at this full "
        "commit; checked when run executes, recorded in run.json tokenspeed_source_check",
    )
    load.add_argument(
        "--require-clean-tokenspeed",
        action="store_true",
        help="refuse to start (status tokenspeed-source-refused) when `git status --porcelain` of "
        "--tokenspeed-source lists anything; checked and recorded with --require-tokenspeed-commit",
    )
    config = run.add_argument_group("serving configuration (--config)")
    config.add_argument(
        "--config", type=Path, help="serving configuration file (config/serving/<model>/)"
    )
    config.add_argument(
        "--emit-job", type=Path, help="write the gpu-queue job for --config; runs nothing"
    )
    config.add_argument(
        "--print-argv",
        action="store_true",
        help="print the configuration's recipe record (the recipe's own --print-argv JSON: argv, env, variant), "
        "as --emit-job records it in recipe_argv, and run nothing; needs --config and --model-path, and "
        "AMD_TRACKING_ROOT in the environment as every command of this script does (the amd-tracking checkout: its "
        "config/ and the default --recipe-root) (--recipe-root, --recipe-env, --server-port and --server-env act as "
        "for a run)",
    )
    config.add_argument(
        "--recipe-root",
        type=Path,
        help="directory of the recipes: the configuration's recipe is RECIPE_ROOT/<model>/<recipe> "
        "(default: amd-tracking's apps/inference_engine_benchmark/recipes)",
    )
    config.add_argument(
        "--model-path", type=Path, help="checkpoint (MODEL_PATH of the recipe, tokenizer)"
    )
    config.add_argument(
        "--tokenspeed-source", type=Path, help="TokenSpeed checkout (GSM8K eval config, corpus)"
    )
    config.add_argument(
        "--client-venv", type=Path, help="EvalScope venv (bin/python, bin/evalscope)"
    )
    config.add_argument(
        "--evalscope-lock",
        type=Path,
        default=EVALSCOPE_LOCK_PATH,
        help="requirements lock the job checks (or builds) the venv against "
        "(default: the committed evalscope-requirements.lock.txt next to this script)",
    )
    config.add_argument(
        "--token-corpus", type=Path, help="prepare_token_corpus.py --format git-docs output"
    )
    config.add_argument(
        "--inferencex",
        type=Path,
        help="InferenceX checkout (its inferencex-e2e/infx runs the infx-agentic clients)",
    )
    config.add_argument(
        "--agentic-python",
        type=Path,
        help="the python of a venv holding agentx-harness with its own pinned dependencies (as InferenceX's "
        "infx/bench/agentic/venv.py builds it, e.g. `uv venv --python 3.11` and `uv pip install -r "
        "infx/bench/agentic/requirements.txt`), its agentx and hf beside it: the infx-agentic clients run there, "
        "and each writes the venv's `pip freeze` to <client>.client-freeze.txt (AGENTIC_PYTHON_RULE); without it "
        "they run in this script's python3",
    )
    config.add_argument(
        "--env-file", type=Path, action="append", default=[], help="file the job sources"
    )
    config.add_argument(
        "--recipe-env",
        action="append",
        default=[],
        metavar="RECIPE_NAME=VALUE",
        help="override one RECIPE_* variable of the configuration's recipe_env for this run (repeatable; e.g. "
        "RECIPE_DECODE_LOG_INTERVAL=1 for a step table); recorded in run.json, and the kv-capacity layout is "
        "looked up with the override (a variable the table lists in pool_neutral_recipe_env aside), so a variant no "
        "table entry measured gives no-expected-value",
    )
    config.add_argument(
        "--server-port",
        type=int,
        help="override the configuration's server port. An attention-DP recipe's DIST_INIT_ADDR follows the "
        "effective port (this one, else the configuration's): 127.0.0.1:<port - 90> whenever that port is not the "
        "recipes' default 31980, unless the configuration sets DIST_INIT_ADDR or the run sets RECIPE_DIST_INIT_ADDR",
    )
    config.add_argument(
        "--client",
        action="append",
        default=[],
        metavar="NAME",
        help="run only this configured client (repeatable; configuration order is kept; unknown names are "
        "refused); recorded in the job header and in run.json selected_clients",
    )
    config.add_argument(
        "--add-client",
        action="append",
        default=[],
        type=Path,
        metavar="FILE",
        help="add the client entries of FILE (one JSON object or a list of them, written as a configuration's "
        "clients) after the configuration's own clients, checked as those are (repeatable, in order; a name the "
        "configuration or an earlier FILE has is refused; ADD_CLIENT_RULE): e.g. an aiperf-dataset client of a "
        "dataset file beside a serving configuration that has none; recorded in the emitted record's added_clients "
        "with each FILE's SHA-256 and in the job header's clients line",
    )
    config.add_argument(
        "--client-duration",
        action="append",
        default=[],
        metavar="NAME=SECONDS",
        help="run the configured infx-agentic client NAME with this AgentX profile duration (DURATION, "
        "agentx profile --benchmark-duration) in place of its configured one (repeatable; a positive integer; "
        "e.g. a serving/agentx_probe.py probe of 1200 s); recorded in the emitted record's "
        "client_duration_overrides, its clients' commands and the job header",
    )
    config.add_argument(
        "--client-eval-batch-size",
        action="append",
        default=[],
        metavar="NAME=N",
        help="run the configured gsm8k client NAME with EvalScope's --eval-batch-size N (its request concurrency) in "
        "place of its eval configuration's (repeatable; a positive integer; GSM8K_BATCH_RULE); recorded in the "
        "emitted record's client_eval_batch_size_overrides, the client's eval_batch_size and the job header",
    )
    config.add_argument(
        "--client-fast-warmup",
        action="append",
        default=[],
        metavar="NAME",
        help="run the configured infx-agentic client NAME in InferenceX's fast mode (AIPERF_EXPERIMENTAL_FAST=1: a "
        "1200 s profile and one warmup request per lane; INFX_FAST_WARMUP) as the measured client NAME"
        + FAST_WARMUP_SUFFIX
        + " (repeatable; not with --client-duration NAME=...); a screen, never a full InferenceX point; recorded in "
        "the emitted record's client_fast_warmup, the job header and run.json fast_warmup",
    )
    config.add_argument(
        "--client-warmup-requests",
        action="append",
        default=[],
        metavar="NAME=N",
        help="run the configured infx-agentic client NAME with N AgentX warmup (cache-pressure) requests per lane, "
        "1 <= N <= 9, in place of the agentx preset's 10, through InferenceX's own client (AIPERF_EXTRA_INPUTS "
        "'<its words, else ignore_eos:true> --warmup-requests-per-lane N', AIPERF_EXPERIMENTAL_FAST=0; "
        "WARMUP_REQUESTS) as the measured client NAME-warmup-N (repeatable; with --client-duration NAME=..., not "
        "with --client-fast-warmup NAME); a screen, never a full InferenceX point; recorded in the emitted record's "
        "client_warmup_requests, the job header and run.json warmup_requests",
    )
    run.add_argument(
        "--otlp-sink",
        nargs="?",
        const="auto",
        metavar="HOST:PORT",
        help="run serving/otlp_sink.py, the job's OTLP/HTTP trace receiver, on HOST:PORT in its own process group "
        "from before the server's start to after its stop (OTLP_SINK_RULE; run.json otlp_sink, spans in "
        "RUN_DIR/otlp-traces.jsonl); with --config the address may be left out (127.0.0.1:<server port + "
        f"{OTLP_SINK_PORT_OFFSET}>) and the recipe gets RECIPE_OTLP_TRACES_ENDPOINT=http://HOST:PORT/v1/traces",
    )
    run.add_argument(
        "--server-profile",
        metavar="A,B",
        help="frame each measured client's admission window with a server profile of these activities (e.g. "
        "EXPERT_LOAD): POST /start_profile once the window opens, /stop_profile when the client ends, on every exit "
        "(SERVER_PROFILE_RULE; serving/server_profile.py); both calls in run.json server_profile and the client's "
        "record; with --config written into the emitted job",
    )
    run.add_argument(
        "--server-profile-dir",
        type=Path,
        help=f"with --server-profile: the profiles' directory, one subdirectory per measured client (default "
        f"RUN_DIR/{SERVER_PROFILE_DIR})",
    )
    run.add_argument(
        "--server-profile-phase",
        choices=("client", "profiling"),
        default="client",
        help="with --server-profile: frame the whole measured client (client, the default) or only AIPerf's "
        "profiling phase as its aiperf.log reports it (profiling; SERVER_PROFILE_RULE)",
    )
    run.add_argument("--keep-going", action="store_true", help="run later clients after a failure")
    run.add_argument(
        "--deadline-utc",
        help="stop clients and server at this ISO 8601 time; with --config "
        "--emit-job it is written into the job (SERVING_DEADLINE_UTC in the job's environment overrides it)",
    )
    run.add_argument("--stop-grace-seconds", type=float, default=180.0)
    run.add_argument(
        "--stall-seconds",
        type=float,
        help="stop a running client and then the server, status server-stalled, when neither server log "
        "(--stdout-log, --stderr-log) has grown for this many seconds while the client ran: a server spinning on "
        "the GPU passes the lease's idle check and would hold the GPUs to the deadline. Growth is a whole new line "
        "other than TokenSpeed's MemoryWatchdog: lines (STALL_IGNORED_LINE), which its watchdog thread keeps writing "
        "from a hung server; after a device-fault line (STALL_FAULT_LINE: a HIP error, a memory access fault, "
        "HSA_STATUS_ERROR) STALL_FAULT_SECONDS (45 s) without growth is enough (off by default; a "
        "configuration's server.stall_seconds sets it for --config)",
    )
    run.add_argument(
        "--record",
        action="append",
        default=[],
        metavar="NAME=COMMAND",
        help="shell command whose output is recorded in run.json before the start (repeatable); it runs with the "
        "--server-env variables, as the server command does (without GPU_IDS / HIP_VISIBLE_DEVICES)",
    )
    run.add_argument(
        "--gpu-processes-command",
        help="shell command listing GPU processes, recorded before the start and after the stop",
    )
    stop = subparsers.add_parser("stop")
    stop.add_argument("--state-file", type=Path, required=True)
    stop.add_argument("--grace-seconds", type=float, required=True)
    stop.add_argument("--reason", default="manual")
    stop.add_argument("--execute", action="store_true")
    stop.add_argument(
        "--vram-release-seconds",
        type=float,
        default=VRAM_RELEASE_SECONDS,
        help="after the group is gone, wait at most this long until no KFD process of our group holds VRAM on the "
        "server's GPUs (recorded as vram_release; 0: no wait)",
    )
    stop.add_argument(
        "--trace-dir",
        type=Path,
        help="TRACED_STOP_RULE: the server runs under rocprofv3 writing CSV or, with PROF_TRACE_PAIRED=1, RocPD: "
        "stop ranks first and record their trace files (run finds DIR from PROF_TRACE_OUT)",
    )
    for traced_parser in (run, stop):
        traced_parser.add_argument(
            "--trace-stop-wait-seconds",
            type=float,
            help="TRACED_STOP_RULE: wait at most this long for every rank of a traced server to exit before the "
            "group stop (default 120; 0: the group stop alone)",
        )
        traced_parser.add_argument(
            "--trace-straggler-seconds",
            type=float,
            help="TRACED_STOP_RULE: a rank still alive without its trace file this long after its SIGINT gets the "
            "straggler signals (default 60)",
        )
        traced_parser.add_argument(
            "--trace-straggler-signals",
            help="TRACED_STOP_RULE: the straggler signals, comma-separated names, sent one by one (default TERM,INT)",
        )
        traced_parser.add_argument(
            "--trace-straggler-interval",
            type=float,
            help="TRACED_STOP_RULE: seconds between two straggler signals (default 10)",
        )
        traced_parser.add_argument(
            "--trace-rank-pattern",
            help="TRACED_STOP_RULE: regular expression on the cmdline of the group's processes that are ranks "
            "(default (^|\\s)tokenspeed::scheduler: the process title, or the --process-title argument of TokenSpeed's "
            "host before it sets the title)",
        )
    guard = subparsers.add_parser(
        "guard", help="stop the started server at a deadline unless it is already gone"
    )
    guard.add_argument("--state-file", type=Path, required=True)
    guard.add_argument("--deadline-utc", required=True, help="ISO 8601, e.g. 2026-11-10T06:00:00Z")
    guard.add_argument("--grace-seconds", type=float, required=True)
    guard.add_argument("--poll-seconds", type=float, default=10.0)
    status = subparsers.add_parser("status")
    status.add_argument("--state-file", type=Path, required=True)
    acceptance = subparsers.add_parser(
        "infx-acceptance",
        help="write the speculative acceptance an infx-agentic point achieved beside its result",
    )
    acceptance.add_argument("--result-dir", type=Path, required=True, help="the point's RESULT_DIR")
    acceptance.add_argument("--inferencex", type=Path, required=True, help="InferenceX checkout")
    acceptance.add_argument("--engine", default="tokenspeed", help="InferenceX spec_decode READERS key")
    acceptance.add_argument("--output", type=Path, required=True)
    pin = subparsers.add_parser(
        "infx-dataset-pin",
        help="fetch an infx-agentic client's trace corpus at a commit, point the cache's main at it and build "
             "its datasets cache (online)",
    )
    pin.add_argument("--inferencex", type=Path, required=True, help="InferenceX checkout")
    pin.add_argument("--revision", required=True, help="the corpus's full 40-hex commit")
    pin.add_argument("--output", type=Path, required=True)
    gsm8k_pin = subparsers.add_parser(
        "gsm8k-dataset-pin",
        help="pin a gsm8k client's dataset at a commit in the Hugging Face cache in use and check that an offline "
             "load reads it (GSM8K_PIN_RULE; the Hub only when the cache is not already complete)",
    )
    gsm8k_pin.add_argument("--dataset", default="openai/gsm8k", help="the Hugging Face dataset (default openai/gsm8k)")
    gsm8k_pin.add_argument("--config", default=None, help="its configuration (default GSM8K_DATASET_CONFIG, main)")
    gsm8k_pin.add_argument("--revision", required=True, help="the dataset's full 40-hex commit")
    gsm8k_pin.add_argument("--output", type=Path, required=True)
    venv_check = subparsers.add_parser(
        "client-venv-check",
        help="the emitted job's client venv check alone: exit 0 when VENV's pip freeze equals LOCK (sorted), else "
             "the differing lines and exit 4 (CLIENT_VENV_CHECK_RULE)",
    )
    venv_check.add_argument("--venv", type=Path, required=True, help="the client venv (its bin/python)")
    venv_check.add_argument("--lock", type=Path, required=True, help="the lock file (pip freeze lines)")
    tree = subparsers.add_parser(
        "tree-check",
        help="run's --require-tokenspeed-commit / --require-clean-tokenspeed checks alone, nothing started: the "
             "verdict and reasons as JSON, exit 0 accepted, 1 refused (TREE_CHECK_CLI_RULE)",
    )
    tree.add_argument("--tokenspeed-source", type=Path, required=True, help="the TokenSpeed checkout to be served")
    tree.add_argument("--require-tokenspeed-commit", help="its required HEAD, a full 40-digit commit hash")
    tree.add_argument("--require-clean-tokenspeed", action="store_true", help="refuse a checkout with any change")
    tree.add_argument("--pythonpath", help="the server's PYTHONPATH (an overlay tree first; default: this "
                      "environment's PYTHONPATH, which run's server inherits)")
    tree.add_argument("--ts-bin", help="the server's TS_BIN (default: this environment's TS_BIN; a profiling wrapper "
                      "is read through PROF_WRAP_BIN, as run reads it)")
    hm = subparsers.add_parser(
        "host-memory-check",
        help="start's host-memory check (HOST_MEMORY_RULE) of an emitted job on this host now, nothing started: the "
             "need, the NUMA nodes' memory and the check as JSON, exit 76 when refused (HOST_MEMORY_CHECK_CLI_RULE)",
    )
    hm.add_argument("--emit-json", type=Path, required=True,
                    help="the JSON run --config ... --emit-job printed (its recipe_argv record, server_env, gpu_count "
                         "and configuration)")
    hm.add_argument("--gpus", help="comma-separated GPU ordinals, one rank each (default 0 to the record's gpu_count - 1)")
    hm.add_argument("--scope", choices=("gpu-node", "host"),
                    help="as --host-memory-scope (default: the configuration's server.host_memory_scope, else gpu-node)")
    hm.add_argument("--host-memory-need-bytes",
                    help="as start's: auto, off or N (default: the configuration's server.host_memory_need_bytes, "
                         "else auto: derived from the record)")
    hm.add_argument("--host-memory-margin-bytes", type=int,
                    help="as start's (default: the configuration's, else 5%% of each node's MemTotal)")
    hm.add_argument("--gpu-count", type=int, default=SERVER_DEFAULTS["gpu_count_host"],
                    help="GPUs of the host, for the KFD ordinal map (default %(default)s)")
    hm.add_argument("--gpu-topology-root", type=Path, default=Path(SERVER_DEFAULTS["topology_root"]))
    hm.add_argument("--node-root", type=Path, default=NODE_ROOT, help="host NUMA nodes (sysfs)")
    hm.add_argument("--proc-root", type=Path, default=Path("/proc"))
    args = parser.parse_args(argv)
    if args.command == "host-memory-check" and args.gpus is not None and not re.fullmatch(r"\d+(,\d+)*", args.gpus):
        parser.error(f"--gpus {args.gpus}: comma-separated GPU ordinals, e.g. 0,1,2,3")
    if args.command == "tree-check":
        if not (args.require_tokenspeed_commit or args.require_clean_tokenspeed):
            parser.error("tree-check needs --require-tokenspeed-commit and/or --require-clean-tokenspeed")
        if args.require_tokenspeed_commit and not re.fullmatch(r"[0-9a-f]{40}", args.require_tokenspeed_commit):
            parser.error("--require-tokenspeed-commit needs a full 40-digit commit hash")
    if args.command == "run" and args.fast_warmup_measure:
        measured = {step["name"] for step in args.steps if step["measure"]}
        stray = sorted(set(args.fast_warmup_measure) - measured)
        if stray and args.config is None:
            parser.error(f"--fast-warmup-measure {stray}: not a --measure name")
    if args.command == "run" and args.warmup_requests_measure:
        measured = {step["name"] for step in args.steps if step["measure"]}
        for item in args.warmup_requests_measure:
            name, _, count = item.partition("=")
            if args.config is None and name not in measured:
                parser.error(f"--warmup-requests-measure {item}: {name!r} is not a --measure name")
            if not re.fullmatch(r"[1-9]", count):
                parser.error(f"--warmup-requests-measure {item}: N is an integer in 1-9")
            if name in args.fast_warmup_measure:
                parser.error(f"--warmup-requests-measure {item}: {name} is also a --fast-warmup-measure")
    if args.command == "run" and args.client_max_seconds:
        measured = {step["name"] for step in args.steps if step["measure"]}
        seen = set()
        for item in args.client_max_seconds:
            name, _, seconds = item.partition("=")
            if args.config is None and name not in measured:
                parser.error(f"--client-max-seconds {item}: {name!r} is not a --measure name")
            if not re.fullmatch(r"[0-9]+(\.[0-9]+)?", seconds) or float(seconds) <= 0:
                parser.error(f"--client-max-seconds {item}: S is a positive number of seconds")
            if name in seen:
                parser.error(f"--client-max-seconds {item}: {name} is given twice")
            seen.add(name)
    if args.command == "run" and args.otlp_sink is not None:
        if args.otlp_sink == "auto" and args.config is None:
            parser.error("--otlp-sink without HOST:PORT needs --config (127.0.0.1:<server port + "
                         f"{OTLP_SINK_PORT_OFFSET}>)")
        if args.otlp_sink != "auto" and not re.fullmatch(r"[A-Za-z0-9.-]+:[0-9]{1,5}", args.otlp_sink):
            parser.error(f"--otlp-sink {args.otlp_sink}: expected HOST:PORT")
    if args.command == "run" and args.server_profile_dir is not None and not args.server_profile:
        parser.error("--server-profile-dir needs --server-profile")
    if args.command == "run" and args.server_profile_phase != "client" and not args.server_profile:
        parser.error("--server-profile-phase needs --server-profile")
    if args.command == "run" and args.server_profile is not None and not [
        x for x in args.server_profile.split(",") if x.strip()
    ]:
        parser.error("--server-profile needs at least one activity, e.g. EXPERT_LOAD")
    if args.command == "run" and args.print_argv:
        if args.config is None:
            parser.error("--print-argv needs --config")
        if args.emit_job is not None or args.execute:
            parser.error("--print-argv runs nothing: not with --emit-job or --execute")
        if args.model_path is None:
            parser.error("--print-argv needs --model-path (the recipe's MODEL_PATH is in its argv)")
    if args.command == "run" and getattr(args, "add_client", None) and args.config is None:
        parser.error("--add-client needs --config (it adds clients to a serving configuration's; ADD_CLIENT_RULE)")
    if args.command == "run" and args.config is None:
        missing = [name for name in START_REQUIRED + ("run_dir",) if getattr(args, name) is None]
        if missing:
            parser.error(
                "run needs "
                + ", ".join("--" + name.replace("_", "-") for name in missing)
                + " (or --config)"
            )
    if (
        args.command == "run"
        and args.config is None
        and getattr(args, "gpu_attribution", None) == "placement"
        and len(args.gpu_ids) < (args.window_gpu_count or args.gpu_count)
    ):
        # gpu_admission.PLACEMENT_RULE needs every GPU of the host: on fewer, no window can admit the load,
        # so the start would only be retried and every point be inadmissible
        parser.error(
            f"--gpu-attribution placement needs every GPU of the host: {len(args.gpu_ids)} --gpu-ids of "
            f"{args.window_gpu_count or args.gpu_count} (--window-gpu-count or --gpu-count); use drm-vram"
        )
    if args.command == "run" and args.emit_job is not None and args.config is None:
        parser.error("--emit-job needs --config")
    if args.command == "run" and (args.require_tokenspeed_commit or args.require_clean_tokenspeed):
        if args.tokenspeed_source is None:
            parser.error(
                "--require-tokenspeed-commit/--require-clean-tokenspeed need --tokenspeed-source"
            )
        if args.require_tokenspeed_commit and not re.fullmatch(
            r"[0-9a-f]{40}", args.require_tokenspeed_commit
        ):
            parser.error("--require-tokenspeed-commit needs a full 40-digit commit hash")
    return args


START_REQUIRED = (
    "command_file",
    "state_file",
    "stdout_log",
    "stderr_log",
    "health_url",
    "timeout_seconds",
    "poll_seconds",
    "gpu_topology_root",
    "gpu_process_root",
    "proc_root",
    "gpu_count",
    "gpu_ids",
    "gpu_poll_seconds",
    "gpu_timeout_seconds",
)


class StepAction(argparse.Action):
    """--client-command and --measure append to one ordered list of client steps."""

    def __call__(self, parser, namespace, values, option_string=None):
        steps = list(getattr(namespace, self.dest, None) or [])
        if option_string == "--measure":
            name, separator, command = values.partition("=")
            if not separator or not re.fullmatch(r"[A-Za-z0-9._-]+", name):
                parser.error(
                    f"--measure needs NAME=COMMAND with NAME in [A-Za-z0-9._-]: {values!r}"
                )
            if any(step.get("name") == name for step in steps):
                parser.error(f"--measure name {name} is used twice")
            steps.append({"measure": True, "name": name, "command": command})
        else:
            steps.append({"measure": False, "command": values})
        setattr(namespace, self.dest, steps)


def extra_step_argv(steps: list[dict]) -> list[str]:
    """--client-command / --measure steps given beside --config, as run options.

    They run after the configuration's own clients, in the order given, on the same server load
    (e.g. a correctness client the configuration does not define)."""
    argv: list[str] = []
    for step in steps:
        if step["measure"]:
            argv += ["--measure", f"{step['name']}={step['command']}"]
        else:
            argv += ["--client-command", step["command"]]
    return argv


def add_start_arguments(start: argparse.ArgumentParser, required: bool = True) -> None:
    start.add_argument("--command-file", type=Path, required=required)
    start.add_argument("--state-file", type=Path, required=required)
    start.add_argument("--stdout-log", type=Path, required=required)
    start.add_argument("--stderr-log", type=Path, required=required)
    start.add_argument("--health-url", required=required)
    start.add_argument("--timeout-seconds", type=float, required=required)
    start.add_argument("--poll-seconds", type=float, required=required)
    start.add_argument("--gpu-topology-root", type=Path, required=required)
    start.add_argument("--gpu-process-root", type=Path, required=required)
    start.add_argument("--proc-root", type=Path, required=required)
    start.add_argument("--gpu-count", type=int, required=required)
    start.add_argument("--gpu-ids", type=int, nargs="+", required=required)
    start.add_argument("--gpu-poll-seconds", type=float, required=required)
    start.add_argument("--gpu-timeout-seconds", type=float, required=required)
    start.add_argument(
        "--ignore-owner-max-vram-bytes",
        type=int,
        default=None,
        help="admit the GPU set despite KFD owners whose VRAM on every target GPU is at most "
        "this many bytes (recorded as ignored_owners in the admission receipt); larger owners still block",
    )
    start.add_argument(
        "--host-lock",
        type=Path,
        action="append",
        default=[],
        help="flock file that serializes every GPU on the host; held by another process = busy",
    )
    memory = start.add_argument_group("host memory (HOST_MEMORY_RULE; exit status 76 = re-queue)")
    memory.add_argument(
        "--host-memory-need-bytes",
        default="auto",
        help="bytes the server pins in host memory per rank (each leased GPU), 'auto' (default: derived from the "
        "recipe's --print-argv record, run --record recipe_argv=...) or 'off' (recorded, not checked)",
    )
    memory.add_argument(
        "--host-memory-margin-bytes",
        type=int,
        help="bytes a checked NUMA node and the host keep beyond the need (default: 5%% of each one's MemTotal)",
    )
    memory.add_argument(
        "--host-memory-scope",
        choices=("gpu-node", "host"),
        default="gpu-node",
        help="check each leased GPU's NUMA node and the host (gpu-node, default) or the host alone",
    )
    memory.add_argument(
        "--host-memory-stall-seconds",
        type=float,
        default=HOST_MEMORY_STALL_SECONDS,
        help="window of the load-stall rule (0: off)",
    )
    memory.add_argument(
        "--node-root", type=Path, default=Path("/sys/devices/system/node"), help="host NUMA nodes (sysfs)"
    )
    start.add_argument("--execute", action="store_true")


# The load's stall window (HOST_MEMORY_RULE): the group's resident memory over the last this many seconds projects
# the pinning.
HOST_MEMORY_STALL_SECONDS = 300.0


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def process_start_ticks(pid: int) -> int | None:
    try:
        raw = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    _, separator, suffix = raw.rpartition(") ")
    if not separator:
        raise RuntimeError(f"invalid process stat for PID {pid}")
    fields = suffix.split()
    if fields[0] == "Z":
        return None
    return int(fields[19])


def process_matches(state: dict[str, object]) -> bool:
    try:
        pid = int(state["pid"])
        expected_ticks = int(state["process_start_ticks"])
        expected_group = int(state["process_group"])
    except (KeyError, TypeError, ValueError):
        # Pre-spawn terminal states such as capacity-timeout intentionally have
        # no process identity. They are valid states, but cannot own a server.
        return False
    actual_ticks = process_start_ticks(pid)
    if actual_ticks != expected_ticks:
        return False
    try:
        return os.getpgid(pid) == expected_group
    except ProcessLookupError:
        return False


def write_state(path: Path, state: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def health_ready(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            return 200 <= response.status < 300
    except (OSError, urllib.error.URLError):
        return False


def wait_for_exit(pid: int, timeout_seconds: float) -> bool:
    deadline = time.monotonic() + timeout_seconds
    while process_start_ticks(pid) is not None:
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.5)
    return True


def wait_for_gpu_admission(
    topology_root: Path,
    process_root: Path,
    proc_root: Path,
    gpu_count: int,
    gpu_ids: list[int],
    poll_seconds: float,
    timeout_seconds: float,
    host_locks: list[Path] = (),
    ignore_owner_max_vram_bytes: int | None = None,
) -> dict[str, object]:
    if poll_seconds <= 0 or timeout_seconds <= 0:
        raise ValueError("GPU admission intervals must be positive")
    started = time.monotonic()
    deadline = started + timeout_seconds
    attempts = 0
    while True:
        attempts += 1
        observe_options = (
            {}
            if ignore_owner_max_vram_bytes is None
            else {"ignore_owner_max_vram_bytes": ignore_owner_max_vram_bytes}
        )
        observation = GPU_ADMISSION.observe_gpu_set(
            topology_root,
            process_root,
            proc_root,
            gpu_count,
            gpu_ids,
            own_pgids=GPU_ADMISSION.own_pgids_from_environment(),
            **observe_options,
        )
        held = GPU_ADMISSION.held_host_locks(host_locks)
        ignored = (
            {
                "ignored_owners": observation.get("ignored_owners", {}),
                "ignore_owner_max_vram_bytes": ignore_owner_max_vram_bytes,
            }
            if ignore_owner_max_vram_bytes is not None
            else {}
        )
        if observation["status"] == "idle" and not held:
            return {
                "status": "idle",
                "gpu_ids": gpu_ids,
                "attempts": attempts,
                "waited_seconds": max(0.0, time.monotonic() - started),
                **ignored,
            }
        now = time.monotonic()
        if now >= deadline:
            return {
                "status": "timeout",
                "gpu_ids": gpu_ids,
                "attempts": attempts,
                "waited_seconds": max(0.0, now - started),
                **ignored,
                "error": (
                    "target GPU set is busy: "
                    + GPU_ADMISSION.summarize_owners(observation)
                    + "".join(f" host-lock={path}" for path in held)
                ),
            }
        time.sleep(min(poll_seconds, deadline - now))


def process_group_exists(process_group: int) -> bool:
    try:
        os.killpg(process_group, 0)
    except ProcessLookupError:
        return False
    return True


def wait_for_process_group_exit(process_group: int, timeout_seconds: float) -> bool:
    deadline = time.monotonic() + timeout_seconds
    while process_group_exists(process_group):
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.1)
    return True


def terminate_started_process_group(process_group: int, grace_seconds: float) -> None:
    """Stop a just-created group whose leader failed during startup.

    This is called synchronously by the process that created the session, so
    the recorded process group cannot have been recycled while members remain.
    """
    if not process_group_exists(process_group):
        return
    os.killpg(process_group, signal.SIGINT)
    if wait_for_process_group_exit(process_group, grace_seconds):
        return
    os.killpg(process_group, signal.SIGTERM)
    if wait_for_process_group_exit(process_group, min(30.0, grace_seconds)):
        return
    os.killpg(process_group, signal.SIGKILL)
    if not wait_for_process_group_exit(process_group, 5.0):
        raise RuntimeError(f"failed startup group {process_group} did not stop")


def terminate_orphaned_process_group(state: dict[str, object], grace_seconds: float) -> None:
    """Stop members a server left in its group after the leader exited.

    A process-group ID stays reserved while any member is alive, so when the
    recorded leader PID is gone or a zombie, a live group with that ID is still
    this server's. A live process at that PID means the group already ended and
    the PID was reused, so nothing is signalled.
    """
    try:
        pid = int(state["pid"])
        process_group = int(state["process_group"])
    except (KeyError, TypeError, ValueError):
        return
    if process_group != pid or process_start_ticks(pid) is not None:
        return
    terminate_started_process_group(process_group, grace_seconds)


GROUP_SWEEP_RULE = (
    "group sweep: after the server's stop, a process group of the server with a live member once the stop's grace "
    "has passed (members its leader left behind: the vLLM runtime's cpuinfo.py --json probes with their "
    "multiprocessing forkserver children, r2-trace) gets SIGTERM, GROUP_SWEEP_GRACE_SECONDS later SIGKILL; every "
    "survivor (pid, ppid, state, command line) is recorded before the signals, and what is left after them"
)
GROUP_SWEEP_GRACE_SECONDS = 10.0
GROUP_SWEEP_KILL_WAIT_SECONDS = 10.0


def group_members(process_group: int, proc_root: Path = Path("/proc")) -> list[dict[str, object]]:
    """Every process of PROCESS_GROUP under PROC_ROOT (this PID namespace), zombies included, by pid: pid, ppid,
    state, comm and command line (arguments joined by spaces, as pgrep -f reads it; "" for a zombie or an unreadable
    one). The one reader of a group's members: group_processes, _group_members and the group sweep use it."""
    found = []
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            raw = (entry / "stat").read_text(encoding="utf-8")
            head, separator, suffix = raw.rpartition(") ")
            fields = suffix.split() if separator else []
            if len(fields) < 3 or int(fields[2]) != process_group:
                continue
            ppid = int(fields[1])
        except (OSError, ValueError):
            continue
        cmdline = ""
        with contextlib.suppress(OSError):
            cmdline = (entry / "cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace").strip()
        found.append({"pid": int(entry.name), "ppid": ppid, "state": fields[0], "comm": head.partition("(")[2],
                      "cmdline": cmdline[:400]})
    return sorted(found, key=lambda member: member["pid"])


def _live_members(process_group: int) -> list[dict[str, object]]:
    return [member for member in group_members(process_group) if member["state"] != "Z"]


def _wait_live_members_gone(process_group: int, timeout_seconds: float) -> bool:
    deadline = time.monotonic() + timeout_seconds
    while _live_members(process_group):
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.25)
    return True


def sweep_process_group(
    process_group: int, wait_seconds: float = 0.0, grace_seconds: float | None = None
) -> dict[str, object] | None:
    """GROUP_SWEEP_RULE for a group that is ours (the caller stopped or reaped its leader): wait at most WAIT_SECONDS
    for its live members to exit by themselves, then SIGTERM, SIGKILL GRACE_SECONDS later; None when no live member
    was left, else the record (survivors before the signals, signals, what is left after them)."""
    grace = GROUP_SWEEP_GRACE_SECONDS if grace_seconds is None else grace_seconds
    if _wait_live_members_gone(process_group, wait_seconds):
        return None
    start = time.monotonic()
    record: dict[str, object] = {"rule": GROUP_SWEEP_RULE, "process_group": process_group, "started_at": utc_now(),
                                 "waited_seconds": wait_seconds, "grace_seconds": grace,
                                 "survivors": group_members(process_group), "signals": []}
    for sig, wait in ((signal.SIGTERM, grace), (signal.SIGKILL, GROUP_SWEEP_KILL_WAIT_SECONDS)):
        try:
            os.killpg(process_group, sig)
        except ProcessLookupError:
            break
        record["signals"].append({"signal": sig.name.removeprefix("SIG"),
                                  "after_seconds": round(time.monotonic() - start, 1)})
        if _wait_live_members_gone(process_group, wait):
            break
    record.update(left=group_members(process_group), live_left=bool(_live_members(process_group)),
                  finished_at=utc_now())
    return record


TRACED_STOP_RULE = (
    "traced stop: a server under rocprofv3 has its ranks (the group's processes whose cmdline matches the rank "
    "pattern) stopped first with SIGINT, not the group, so TokenSpeed's launcher does not SIGKILL a slow rank 30 s "
    "later; the stop waits until every rank has exited (rocprofv3 writes DIR/<pid>_kernel_trace.csv when the process "
    "finalizes), at most the wait bound, and a rank still alive without its trace file after the straggler delay gets "
    "the straggler signals one by one; then the group stop"
)
TRACED_STOP_DEFAULTS = {
    "wait_seconds": 120.0,
    "straggler_seconds": 60.0,
    "straggler_signals": "TERM,INT",
    "straggler_interval": 10.0,
    "rank_pattern": r"(^|\s)tokenspeed::scheduler",
}
TRACED_STOP_POLL_SECONDS = 0.5


def _proc_stat_fields(pid: int) -> list[str] | None:
    """/proc/PID/stat's fields after the command name (state first, then ppid, pgrp, ...), None when gone."""
    try:
        raw = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    except (FileNotFoundError, ProcessLookupError):
        return None
    _, separator, suffix = raw.rpartition(") ")
    return suffix.split() if separator else None


def group_processes(process_group: int, pattern: str) -> list[dict[str, object]]:
    """The live processes of PROCESS_GROUP whose cmdline (arguments joined by spaces, as pgrep -f reads it) matches
    PATTERN, by pid (group_members)."""
    regex = re.compile(pattern)
    return [{"pid": member["pid"], "cmdline": str(member["cmdline"])[:200]} for member in group_members(process_group)
            if member["state"] != "Z" and regex.search(str(member["cmdline"]))]


def _process_gone(pid: int) -> bool:
    fields = _proc_stat_fields(pid)
    return fields is None or fields[0] == "Z"


def _trace_file(trace_dir: Path, pid: int) -> dict[str, object]:
    path = trace_dir / f"{pid}_kernel_trace.csv"
    size = path.stat().st_size if path.is_file() else None
    return {"trace_file": str(path), "trace_bytes": size, "trace_written": bool(size)}


def _rocpd_files(trace_dir: Path, pid: int) -> dict[Path, tuple[int, int, int]]:
    """Inode, modification time and bytes of this %pid% output and its SQLite sidecars."""
    files = {}
    for path in trace_dir.rglob(f"{pid}*.db*"):
        if not re.fullmatch(rf"{pid}(?:_[^.]+)?\.db(?:-journal|-wal|-shm)?", path.name):
            continue
        with contextlib.suppress(OSError):  # SQLite can remove a journal between listing and stat
            info = path.lstat()
            if stat.S_ISREG(info.st_mode):
                files[path] = (info.st_ino, info.st_mtime_ns, info.st_size)
    return files


def _rocpd_evidence(files, initial, exited: bool) -> dict[str, object]:
    databases = [path for path in files if path.suffix == ".db"]
    path = databases[0] if len(databases) == 1 else None
    sizes = {str(p): size for p, (_, _, size) in files.items()}
    size = sizes.get(str(path))
    if not files:
        status = "missing"
    elif files.items() <= initial.items():
        status = "unchanged"
    elif not exited or len(files) != 1 or not size:
        status = "incomplete"
    else:
        # Neither exit nor a closed-looking SQLite file proves PID, integrity or collection coverage.
        status = "unverified"
    return {"trace_file": str(path) if path else None, "trace_bytes": size, "trace_status": status,
            "trace_files": sizes, "trace_written": None if status == "unverified" else False}


def traced_stop_ranks(process_group: int, settings: dict[str, object]) -> dict[str, object]:
    """TRACED_STOP_RULE: SIGINT to each rank of PROCESS_GROUP, wait until all have exited (at most wait_seconds),
    the straggler signals to each rank still alive without its trace file; the per-rank record."""
    trace_dir = Path(str(settings["trace_dir"]))
    wait_seconds = float(settings["wait_seconds"])
    straggler_seconds = float(settings["straggler_seconds"])
    interval = float(settings["straggler_interval"])
    names = [name.strip().upper().removeprefix("SIG") for name in str(settings["straggler_signals"]).split(",")
             if name.strip()]
    signals = [getattr(signal, f"SIG{name}") for name in names]
    record: dict[str, object] = {
        "rule": TRACED_STOP_RULE,
        "trace_dir": str(trace_dir),
        "rank_pattern": settings["rank_pattern"],
        "wait_seconds": wait_seconds,
        "straggler_seconds": straggler_seconds,
        "straggler_signals": names,
        "straggler_interval": interval,
        "started_at": utc_now(),
    }
    paired = settings.get("paired", False)
    if paired:
        record.update(paired=True, rule=(
            "traced stop: SIGINT to matching ranks first, skip straggler signals on RocPD writer activity, "
            "then group stop at rank exit or the wait bound. Validate databases separately after shutdown."
        ))
    ranks = group_processes(process_group, str(settings["rank_pattern"]))
    if not ranks:
        record.update(ranks=[], note="no process of the group matches the rank pattern", waited_seconds=0.0)
        return record
    if paired:
        # prof.sh creates a fresh directory and samples the clock before exec. A rank can already
        # be finalizing when we arrive. Without the sample require a change since this snapshot.
        before = None
        with contextlib.suppress(OSError):
            before = (trace_dir / "before.json").stat().st_mtime_ns
        initial = {}
        for rank in ranks:
            pid = int(rank["pid"])
            initial[pid] = {p: stamp for p, stamp in _rocpd_files(trace_dir, pid).items()
                            if before is None or stamp[1] < before}
    start = time.monotonic()
    for rank in ranks:
        rank.update(signals=[{"signal": "INT", "after_seconds": 0.0}], exited_after_seconds=None)
        with contextlib.suppress(ProcessLookupError):
            os.kill(int(rank["pid"]), signal.SIGINT)
    sent = 0
    while True:
        elapsed = time.monotonic() - start
        for rank in ranks:
            if rank["exited_after_seconds"] is None and _process_gone(int(rank["pid"])):
                rank["exited_after_seconds"] = round(elapsed, 1)
        alive = [rank for rank in ranks if rank["exited_after_seconds"] is None]
        if not alive or elapsed >= wait_seconds:
            break
        if sent < len(signals) and elapsed >= straggler_seconds + sent * interval:
            for rank in alive:
                pid = int(rank["pid"])
                if paired:
                    if "writer_seen_after_seconds" in rank:
                        continue  # a transient journal may have vanished
                    if _rocpd_files(trace_dir, pid).items() - initial[pid].items():
                        rank["writer_seen_after_seconds"] = round(elapsed, 1)
                        continue
                elif _trace_file(trace_dir, pid)["trace_written"]:
                    continue  # rocprofv3 is writing it: the rank finalizes, it is no straggler
                with contextlib.suppress(ProcessLookupError):
                    os.kill(int(rank["pid"]), signals[sent])
                rank["signals"].append({"signal": names[sent], "after_seconds": round(elapsed, 1)})
            sent += 1
        time.sleep(TRACED_STOP_POLL_SECONDS)
    for rank in ranks:
        pid = int(rank["pid"])
        if paired:
            rank.update(_rocpd_evidence(_rocpd_files(trace_dir, pid), initial[pid],
                                        rank["exited_after_seconds"] is not None))
        else:
            rank.update(_trace_file(trace_dir, pid))
    written = [rank["trace_written"] for rank in ranks]
    record.update(
        ranks=ranks,
        waited_seconds=round(time.monotonic() - start, 1),
        all_exited=all(rank["exited_after_seconds"] is not None for rank in ranks),
        all_written=None if all(value is None for value in written) else all(written),
        finished_at=utc_now(),
    )
    return record


def traced_stop_settings(args: argparse.Namespace) -> dict[str, object] | None:
    """TRACED_STOP_RULE's settings for run's or stop's ARGS: the trace directory (stop --trace-dir, else for run
    PROF_TRACE_OUT of the server's environment when TS_BIN is profiling/prof.sh), the wait and straggler options;
    None for an untraced server or --trace-stop-wait-seconds 0."""
    trace_dir = getattr(args, "trace_dir", None)
    environment = server_environment(args)
    if trace_dir is None and getattr(args, "command", None) == "run":
        if os.path.basename(environment.get("TS_BIN") or "") == "prof.sh" and environment.get("PROF_TRACE_OUT"):
            trace_dir = environment["PROF_TRACE_OUT"]
    wait_seconds = getattr(args, "trace_stop_wait_seconds", None)
    wait_seconds = TRACED_STOP_DEFAULTS["wait_seconds"] if wait_seconds is None else wait_seconds
    if not trace_dir or wait_seconds <= 0:
        return None
    settings = {"trace_dir": str(trace_dir), "wait_seconds": float(wait_seconds)}
    if environment.get("PROF_TRACE_PAIRED") == "1":
        settings["paired"] = True
    for key in ("straggler_seconds", "straggler_signals", "straggler_interval", "rank_pattern"):
        value = getattr(args, f"trace_{key}", None)
        settings[key] = TRACED_STOP_DEFAULTS[key] if value is None else value
    for name in str(settings["straggler_signals"]).split(","):
        if name.strip() and not hasattr(signal, "SIG" + name.strip().upper().removeprefix("SIG")):
            raise ValueError(f"--trace-straggler-signals: no signal {name!r}")
    return settings


def _traced_stop_or_none(args: argparse.Namespace) -> dict[str, object] | None:
    """traced_stop_settings for run's final stop, which must stop the server whatever its options say: an option
    main() did not check (run called as a function) stops it as an untraced server."""
    try:
        return traced_stop_settings(args)
    except ValueError:
        return None


def terminate_process_group(
    state: dict[str, object], grace_seconds: float, traced: dict[str, object] | None = None
) -> dict[str, object] | None:
    """Stop the recorded group: SIGINT, SIGTERM after grace_seconds, SIGKILL. With TRACED (traced_stop_settings),
    first TRACED_STOP_RULE's rank stop, whose record is returned."""
    if not process_matches(state):
        terminate_orphaned_process_group(state, grace_seconds)
        return None
    traced_record = traced_stop_ranks(int(state["process_group"]), traced) if traced else None
    if traced_record is not None:
        # a launcher whose ranks all exited exits too (TokenSpeed's does): reap it when it is our child (run's
        # server), so its zombie does not keep the group alive for the group stop below
        _reap_child(int(state["pid"]))
    if traced_record is not None and not process_matches(state):
        terminate_orphaned_process_group(state, grace_seconds)
        return traced_record
    process_group = int(state["process_group"])
    pid = int(state["pid"])
    os.killpg(process_group, signal.SIGINT)
    if wait_for_exit(pid, grace_seconds):
        return traced_record
    if not process_matches(state):
        return traced_record
    os.killpg(process_group, signal.SIGTERM)
    if wait_for_exit(pid, min(30.0, grace_seconds)) and wait_for_process_group_exit(
        process_group, 10.0
    ):
        return traced_record
    # A server whose ranks are stuck in a device wait ignores SIGINT and SIGTERM.
    # Escalate to SIGKILL for exactly the recorded group; a group id stays in use
    # while any member lives, so it cannot have been recycled.
    try:
        os.killpg(process_group, signal.SIGKILL)
    except ProcessLookupError:
        return traced_record
    if not wait_for_process_group_exit(process_group, 30.0):
        raise RuntimeError(f"server process group {process_group} did not stop")
    return traced_record


STARTUP_TIMEOUT_RULE = (
    "readiness timeout: a server not ready by --timeout-seconds is stopped (its group, SIGINT then SIGTERM after "
    "STARTUP_STOP_GRACE_SECONDS, then SIGKILL) and the start ends as status startup-timeout with error 'server health "
    "check timed out: URL'; when that stop fails, its error is recorded beside the timeout (server.json "
    "startup_stop_error, run.json startup_stop) and run's own stop on its exit path tries the group again"
)
STARTUP_STOP_GRACE_SECONDS = 30.0


class StartupTimeout(RuntimeError):
    """The readiness deadline passed (STARTUP_TIMEOUT_RULE); stop_error is the failure of the group stop that
    followed ("<type>: <message>"), None when the group stopped."""

    def __init__(self, message: str, stop_error: str | None = None) -> None:
        super().__init__(message)
        self.stop_error = stop_error


def start_server(args: argparse.Namespace, on_spawn=None) -> dict[str, object]:
    """Admit, spawn, wait for health. on_spawn(state) runs right after the spawn (process group known)."""
    command_file = args.command_file.resolve()
    if not command_file.is_file():
        raise FileNotFoundError(command_file)
    if args.timeout_seconds <= 0 or args.poll_seconds <= 0:
        raise ValueError("timeouts must be positive")
    subprocess.run(["bash", "-n", str(command_file)], check=True)
    command_text = command_file.read_text(encoding="utf-8")
    if "GPU_IDS" not in command_text:
        raise ValueError("server command must consume the admitted GPU_IDS")
    if re.search(
        r"^\s*(?:export\s+)?HIP_VISIBLE_DEVICES=[0-9,]+\s*$",
        command_text,
        flags=re.MULTILINE,
    ):
        raise ValueError("server command must not hardcode HIP_VISIBLE_DEVICES")
    plan: dict[str, object] = {
        "schema_version": 1,
        "action": "start",
        "execute": args.execute,
        "command_file": str(command_file),
        "command_sha256": sha256_file(command_file),
        "state_file": str(args.state_file.resolve()),
        "health_url": args.health_url,
        "gpu_ids": args.gpu_ids,
        "host_locks": [str(path) for path in args.host_lock],
        # the roots `stop` reads KFD from (its VRAM-release wait)
        "gpu_count": args.gpu_count,
        "gpu_topology_root": str(args.gpu_topology_root),
        "gpu_process_root": str(args.gpu_process_root),
        "proc_root": str(args.proc_root),
    }
    if not args.execute:
        return plan
    if args.state_file.is_file():
        existing = json.loads(args.state_file.read_text(encoding="utf-8"))
        if existing.get("status") == "running" and process_matches(existing):
            raise RuntimeError(f"server already running: {args.state_file}")

    admission = wait_for_gpu_admission(
        args.gpu_topology_root.resolve(),
        args.gpu_process_root.resolve(),
        args.proc_root.resolve(),
        args.gpu_count,
        args.gpu_ids,
        args.gpu_poll_seconds,
        args.gpu_timeout_seconds,
        args.host_lock,
        getattr(args, "ignore_owner_max_vram_bytes", None),
    )
    plan["gpu_admission"] = admission
    if admission["status"] != "idle":
        state = {**plan, "status": "capacity-timeout"}
        write_state(args.state_file, state)
        raise RuntimeError(str(admission["error"]))

    # HOST_MEMORY_RULE before the spawn: the need, every NUMA node's memory, the GPUs' nodes and the time zone.
    environment = server_environment(args)
    scope = getattr(args, "host_memory_scope", None) or "gpu-node"
    margin = getattr(args, "host_memory_margin_bytes", None)
    node_root = Path(getattr(args, "node_root", None) or NODE_ROOT)
    need = resolve_host_memory(args, getattr(args, "recipe_record", None))
    try:
        gpu_nodes = gpu_numa_nodes(args.gpu_topology_root.resolve(), args.gpu_count, list(args.gpu_ids))
    except (OSError, RuntimeError, ValueError) as error:
        gpu_nodes = {str(gpu): None for gpu in args.gpu_ids}
        need["gpu_nodes_error"] = f"{type(error).__name__}: {error}"
    memory = host_numa_memory(node_root, args.proc_root.resolve())
    host_memory = {
        "rule": HOST_MEMORY_RULE,
        "need": need,
        "ranks": len(args.gpu_ids),
        "scope": scope,
        "ranks_cpu_bound": False,
        "margin_bytes": margin,
        "margin_fraction": None if margin is not None else HOST_MEMORY_MARGIN_FRACTION,
        "gpu_numa_nodes": gpu_nodes,
        "at_start": memory,
        "check": host_memory_check(need, memory, gpu_nodes, scope, margin,
                                   engram_host_table_dirs_check(need, environment)),
    }
    plan["host_memory"] = host_memory
    plan["server_time_zone"] = server_time_zone(environment)
    args.host_memory_last = {"host_memory": host_memory, "server_time_zone": plan["server_time_zone"]}
    if host_memory["check"]["status"] == "refused":
        reason = host_memory["check"]["reason"]
        write_state(args.state_file, {**plan, "status": "host-memory-refused", "host_memory_reason": reason})
        raise HostMemoryShort("host-memory-refused", reason, host_memory)

    args.stdout_log.parent.mkdir(parents=True, exist_ok=True)
    args.stderr_log.parent.mkdir(parents=True, exist_ok=True)
    stderr_offset = args.stderr_log.stat().st_size if args.stderr_log.is_file() else 0
    with (
        args.stdout_log.open("ab", buffering=0) as stdout,
        args.stderr_log.open("ab", buffering=0) as stderr,
    ):
        visible_devices = ",".join(str(gpu_id) for gpu_id in args.gpu_ids)
        environment["GPU_IDS"] = visible_devices
        environment["HIP_VISIBLE_DEVICES"] = visible_devices
        process = subprocess.Popen(
            ["bash", str(command_file)],
            stdin=subprocess.DEVNULL,
            stdout=stdout,
            stderr=stderr,
            env=environment,
            start_new_session=True,
        )
    start_ticks = process_start_ticks(process.pid)
    if start_ticks is None:
        raise RuntimeError("server process exited before its identity was recorded")
    state = {
        **plan,
        "status": "starting",
        "pid": process.pid,
        "process_group": os.getpgid(process.pid),
        "process_start_ticks": start_ticks,
        "stdout_log": str(args.stdout_log.resolve()),
        "stderr_log": str(args.stderr_log.resolve()),
    }
    write_state(args.state_file, state)
    if on_spawn is not None:
        on_spawn(state)
    deadline = time.monotonic() + args.timeout_seconds
    stall_seconds = float(getattr(args, "host_memory_stall_seconds", HOST_MEMORY_STALL_SECONDS) or 0)
    watch = (
        LoadStallWatch(need, gpu_nodes, scope, margin, stall_seconds, deadline)
        if int(need.get("per_rank_bytes") or 0) > 0 and stall_seconds > 0
        else None
    )
    while time.monotonic() < deadline:
        if watch is not None:
            stalled = watch.observe(
                time.monotonic(),
                group_resident_bytes(int(state["process_group"]), args.proc_root.resolve()),
                host_numa_memory(node_root, args.proc_root.resolve()),
            )
            if stalled:
                crashed = startup_exception(args.stderr_log, stderr_offset)
                terminate_process_group(state, 30.0)
                if crashed is not None:
                    # A crashed server stops growing too; that is a failed start, not one to re-queue.
                    state.update(status="failed", host_memory_stall=watch.last, startup_exception=crashed)
                    write_state(args.state_file, state)
                    raise RuntimeError(f"server died during startup: {crashed}")
                state.update(status="host-memory-stalled", host_memory_reason=stalled, host_memory_stall=watch.last)
                write_state(args.state_file, state)
                args.host_memory_last["stall"] = watch.last
                raise HostMemoryShort("host-memory-stalled", stalled, host_memory)
        return_code = process.poll()
        if return_code is not None:
            process_group = int(state["process_group"])
            terminate_started_process_group(process_group, 5.0)
            state.update(
                {
                    "status": "failed",
                    "return_code": return_code,
                    "process_group_cleaned": not process_group_exists(process_group),
                }
            )
            write_state(args.state_file, state)
            raise RuntimeError(f"server exited during startup with code {return_code}")
        if health_ready(args.health_url):
            state["status"] = "running"
            state["gpu_queue_holder"] = GPU_ADMISSION.mark_server_ready()
            write_state(args.state_file, state)
            return state
        time.sleep(args.poll_seconds)
    # STARTUP_TIMEOUT_RULE: the timeout is what ended the start; a failed stop is recorded beside it, not in its place
    stop_error = None
    try:
        terminate_process_group(state, STARTUP_STOP_GRACE_SECONDS)
    except Exception as failure:  # noqa: BLE001 - recorded beside the timeout
        stop_error = f"{type(failure).__name__}: {failure}"
    state["status"] = "startup-timeout"
    if stop_error is not None:
        state["startup_stop_error"] = stop_error
    write_state(args.state_file, state)
    raise StartupTimeout(f"server health check timed out: {args.health_url}", stop_error)


def stop_server(args: argparse.Namespace) -> dict[str, object]:
    if args.grace_seconds <= 0:
        raise ValueError("grace-seconds must be positive")
    if not args.state_file.is_file():
        raise FileNotFoundError(args.state_file)
    state = json.loads(args.state_file.read_text(encoding="utf-8"))
    result = {
        "schema_version": 1,
        "action": "stop",
        "execute": args.execute,
        "state_file": str(args.state_file.resolve()),
        "pid": state.get("pid"),
        "process_group": state.get("process_group"),
        "matched": process_matches(state),
        "reason": args.reason,
    }
    if not args.execute:
        return result
    release_seconds = float(getattr(args, "vram_release_seconds", VRAM_RELEASE_SECONDS))
    own_kfd = own_kfd_vram(state) if release_seconds > 0 and process_matches(state) else None
    traced = getattr(args, "traced_stop", None)
    if traced is None and getattr(args, "trace_dir", None):
        traced = traced_stop_settings(args)
    # GROUP_SWEEP_RULE: the group is ours when its leader is (matched) or, as terminate_orphaned_process_group
    # reads it, when the leader led it and is gone or a zombie (a group ID stays reserved while a member lives)
    try:
        pid, process_group = int(state["pid"]), int(state["process_group"])
        ours = bool(result["matched"]) or (process_group == pid and process_start_ticks(pid) is None)
    except (KeyError, TypeError, ValueError):
        ours = False
    traced_record = terminate_process_group(state, args.grace_seconds, traced)
    if traced_record is not None:
        result["traced_stop"] = traced_record
    if ours:
        _reap_child(pid)  # run's server: its zombie leader is not a member left behind
        sweep = sweep_process_group(process_group, max(10.0, args.grace_seconds))
        if sweep is not None:
            result["group_sweep"] = sweep
    state.update({"status": "stopped", "stop_reason": args.reason, "stopped_at": utc_now()})
    if own_kfd is not None:
        # KFD frees a stopped rank's VRAM a few seconds after the process is gone:
        # the GPUs are released only when none of our KFD PIDs holds VRAM on them.
        state["vram_release"] = wait_vram_released(state, own_kfd, release_seconds)
        result["vram_release"] = state["vram_release"]
    write_state(args.state_file, state)
    result["status"] = "stopped"
    result["matched"] = False
    return result


VRAM_RELEASE_SECONDS = 60.0


def _kfd_roots(state: dict) -> tuple[Path, Path, Path, int, list[int]]:
    return (
        Path(state.get("gpu_topology_root") or SERVER_DEFAULTS["topology_root"]),
        Path(state.get("gpu_process_root") or SERVER_DEFAULTS["process_root"]),
        Path(state.get("proc_root") or SERVER_DEFAULTS["proc_root"]),
        int(state.get("gpu_count") or SERVER_DEFAULTS["gpu_count_host"]),
        [int(gpu) for gpu in state.get("gpu_ids") or []],
    )


def own_kfd_vram(state: dict) -> dict:
    """Before a stop: the KFD PIDs of the server's process group (gpu_admission.own_kfd_owners, by DRM fdinfo VRAM)
    and their VRAM on its GPUs, {"pids": {KFD PID: {GPU: bytes}}, "own": {KFD PID: our PID}} or {"error": ...}."""
    topology, process, proc, count, gpus = _kfd_roots(state)
    if not gpus:
        return {"error": "no gpu_ids in the state"}
    try:
        held = GPU_ADMISSION.vram_by_process(topology, process, count, gpus)
        vram: dict[int, dict[int, int]] = {}
        for gpu, by_pid in held.items():
            for pid, value in by_pid.items():
                vram.setdefault(pid, {})[gpu] = value
        own = GPU_ADMISSION.own_kfd_owners(set(vram), vram, [int(state["process_group"])], proc)
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        return {"error": f"{type(error).__name__}: {error}"}
    return {
        "pids": {str(pid): {str(g): v for g, v in vram[pid].items()} for pid in sorted(own)},
        "own": {str(pid): own[pid] for pid in sorted(own)},
    }


def wait_vram_released(state: dict, own_kfd: dict, timeout: float, poll: float = 0.5) -> dict:
    """Wait (bounded) until none of ``own_kfd``'s KFD PIDs holds VRAM on the server's GPUs; the record of the wait."""
    record = {"own_kfd_pids": own_kfd.get("pids", {}), "timeout_seconds": timeout}
    if "error" in own_kfd:
        return {**record, "released": None, "error": own_kfd["error"]}
    topology, process, _, count, gpus = _kfd_roots(state)
    pids = {int(pid) for pid in own_kfd.get("pids", {})}
    started = time.monotonic()
    left: dict = {}
    while True:
        try:
            held = GPU_ADMISSION.vram_by_process(topology, process, count, gpus)
        except (OSError, RuntimeError, ValueError) as error:
            return {**record, "released": None, "error": f"{type(error).__name__}: {error}"}
        left = {str(pid): {str(g): held[g][pid] for g in gpus if pid in held[g]} for pid in pids}
        left = {pid: row for pid, row in left.items() if row}
        waited = time.monotonic() - started
        if not left or waited >= timeout:
            break
        time.sleep(poll)
    return {**record, "released": not left, "waited_seconds": round(waited, 3), "left": left, "checked_at": utc_now()}


def guard_server(args: argparse.Namespace) -> dict[str, object]:
    deadline = datetime.datetime.fromisoformat(args.deadline_utc.replace("Z", "+00:00"))
    if deadline.tzinfo is None:
        raise ValueError("--deadline-utc needs a time zone, e.g. a trailing Z")
    if args.poll_seconds <= 0:
        raise ValueError("poll-seconds must be positive")
    state = json.loads(args.state_file.read_text(encoding="utf-8"))
    while datetime.datetime.now(datetime.timezone.utc) < deadline:
        if not process_matches(state):
            return {"schema_version": 1, "action": "guard", "status": "server-gone"}
        time.sleep(args.poll_seconds)
    args.reason, args.execute = "guard deadline", True
    return {**stop_server(args), "action": "guard"}


# ---- host memory: the server's pinned host need, the host's NUMA nodes, fail fast (HOST_MEMORY_RULE) ----

# Exit status of `run` / `start` when a start ended for host memory (status host-memory-refused before the spawn,
# host-memory-stalled during the load): the caller re-queues the job; any other non-zero status is a failure.
HOST_MEMORY_EXIT_STATUS = 76
HOST_MEMORY_STATUSES = ("host-memory-refused", "host-memory-stalled")
NODE_ROOT = Path("/sys/devices/system/node")
# Margin a checked NUMA node (or the host) keeps beyond the need: this fraction of its MemTotal (TokenSpeed's own
# reserve for host tables it places, models/deepseek_v41_engram.py _CUMEM_NUMA_RESERVE), unless
# --host-memory-margin-bytes gives one value for every node.
HOST_MEMORY_MARGIN_FRACTION = 0.05
# TokenSpeed's other pinned host allocation per rank beside a host Engram table: the L2 executor's retraction
# snapshot pool (cache/l2/executor.py "Host pinned memory budget: ... snapshot reservation=", decimal GB). It
# follows the KV pool, so it is largest at the fewest slots: DP2TP2 4.57 GB a rank at C=64 (max_num_seqs 192),
# 4.36 GB at C=256, 4.02 GB at C=384 (slots 256); upstream main plus the DSV4.1 enablement commits at 2 GPUs,
# 5.04 GB on TP2 at C=64, 4.51, 4.22 and 3.88 GB on attention DP2 at C=128, 256 and 384 (384 slots a rank);
# rounded up above the largest.
TOKENSPEED_OTHER_PINNED_PER_RANK_BYTES = 5_500_000_000
# Where TokenSpeed puts a shared host Engram table of several ranks (main 2e9b2d7692e0a29f1fa0c9587dd2e4ee28d45231,
# models/deepseek_v41_engram.py): without NVIDIA cuMem (resolve_engram_host_alloc, host_memory.platform_supported:
# NVIDIA only; --engram-host-table-alloc auto or mmap) one writer rank a host creates a file of the whole table, which
# every rank maps and registers (_allocate_mmap_rows), in --engram-host-table-dir or else the first of these
# directories, then the server's temporary directory, that is writable and has the table's bytes plus
# ENGRAM_HOST_TABLE_DIR_MARGIN_BYTES free (_host_table_dir), one table after the other; with none it raises OSError
# after the spawn ("No filesystem with N free bytes for an Engram host table").
ENGRAM_HOST_TABLE_DIRS = ("/dev/shm", "/scratch", "/tmp")
ENGRAM_HOST_TABLE_DIR_MARGIN_BYTES = 1 << 30
HOST_MEMORY_RULE = (
    "need: the bytes the server pins in host memory per rank (each leased GPU one rank), --host-memory-need-bytes N, "
    "or derived (auto) from the recipe's --print-argv record: with --engram-host-table, the checkpoint's Engram "
    "tables (every layers.*.engram.embed weight and scale: rows x (dim + dim/32) bytes, rows / attention TP per rank "
    "for --engram-host-table-layout sharded, the whole table once per host for shared) plus "
    "TOKENSPEED_OTHER_PINNED_PER_RANK_BYTES for a TokenSpeed recipe; a reference-engine recipe or no record needs 0 "
    "(recorded, not checked). A shared table of several ranks (unless --engram-host-table-alloc cumem) is also a file: "
    "each table in turn needs a directory, --engram-host-table-dir or the first writable of ENGRAM_HOST_TABLE_DIRS and "
    "the server's TMPDIR (else /tmp), whose filesystem has its bytes plus ENGRAM_HOST_TABLE_DIR_MARGIN_BYTES free "
    "after the tables placed before it (check node engram-host-table-dir), else refused (host-memory-refused). "
    "Available memory of a NUMA node: MemFree + Active(file) + Inactive(file) + "
    "SReclaimable of /sys/devices/system/node/nodeN/meminfo (what reclaim can give; other users' shared memory is "
    "not in it); of the host: /proc/meminfo MemAvailable. Before the spawn (scope gpu-node, the default: ranks are "
    "not CPU-bound on ROCm, TokenSpeed binds NUMA-local CPUs on NVIDIA only, and a rank's host table is faulted "
    "where it runs): refused (host-memory-refused) when a leased GPU's NUMA "
    "node (KFD topology io_link) cannot hold the need of the ranks on it plus the margin, or the host cannot hold "
    "every rank's need plus its margin (scope host: the host alone). During the load (spawn to readiness), with "
    "--host-memory-stall-seconds S > 0: stalled (host-memory-stalled; our server group stopped) when a leased "
    "GPU's node has less MemFree than the need still to pin there (need total less the group's RssAnon + RssShmem) "
    "plus the margin, and at the group's growth rate over the last S s the rest cannot be pinned before the "
    "readiness deadline. Both end the start with exit status 76 for the caller to re-queue. A stall whose server "
    "log gained a Python traceback since the spawn is a crash, not host memory: a failed start (exit 1)."
)


class HostMemoryShort(RuntimeError):
    """A start ended for host memory: status (HOST_MEMORY_STATUSES) and a one-line reason."""

    def __init__(self, status: str, reason: str, record: dict | None = None):
        super().__init__(reason)
        self.status, self.reason, self.record = status, reason, record or {}


def _meminfo(path: Path) -> dict[str, int]:
    """A meminfo file in bytes by field (`Node N ` prefixes dropped)."""
    out: dict[str, int] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        words = line.split()
        if words[:1] == ["Node"]:
            words = words[2:]
        if len(words) >= 2 and words[0].endswith(":") and words[1].isdigit():
            unit = 1024 if words[2:3] == ["kB"] else 1
            out[words[0][:-1]] = int(words[1]) * unit
    return out


def host_numa_memory(node_root: Path = NODE_ROOT, proc_root: Path = Path("/proc")) -> dict:
    """Every host NUMA node's memory (bytes; "available" = MemFree + Active(file) + Inactive(file) + SReclaimable)
    and the host's /proc/meminfo MemTotal, MemFree, MemAvailable and Shmem."""
    nodes = {}
    for directory in sorted(node_root.glob("node[0-9]*"), key=lambda p: int(p.name[4:])):
        info = _meminfo(directory / "meminfo")
        fields = ("MemTotal", "MemFree", "Active(file)", "Inactive(file)", "SReclaimable", "Shmem", "FilePages")
        row = {name: info.get(name) for name in fields}
        row["available"] = sum(info.get(name, 0) for name in ("MemFree", "Active(file)", "Inactive(file)", "SReclaimable"))
        nodes[directory.name[4:]] = row
    host = {}
    with contextlib.suppress(OSError):
        info = _meminfo(proc_root / "meminfo")
        host = {name: info.get(name) for name in ("MemTotal", "MemFree", "MemAvailable", "Shmem")}
    return {"read_at": utc_now(), "nodes": nodes, "host": host}


def gpu_numa_nodes(topology_root: Path, gpu_count: int, gpu_ids: list[int]) -> dict[str, int | None]:
    """{GPU ordinal: its host NUMA node}: the CPU node (gpu_id 0) its KFD topology node's io_link reaches; KFD
    numbers its CPU nodes in NUMA node order. None when the topology does not say."""
    nodes: dict[int, dict] = {}
    for node in topology_root.iterdir():
        if node.is_dir() and node.name.isdigit():
            gpu_id = None
            with contextlib.suppress(OSError, ValueError):
                gpu_id = int((node / "gpu_id").read_text(encoding="utf-8").strip())
            nodes[int(node.name)] = {"gpu_id": gpu_id, "dir": node}
    cpu_nodes = sorted(n for n, info in nodes.items() if not info["gpu_id"])
    by_kfd_id = {info["gpu_id"]: n for n, info in nodes.items() if info["gpu_id"]}
    kfd_ids = GPU_ADMISSION.gpu_id_map(topology_root, gpu_count)
    out: dict[str, int | None] = {}
    for gpu in gpu_ids:
        node = by_kfd_id.get(kfd_ids.get(gpu))
        found = None
        for link in sorted((nodes[node]["dir"] / "io_links").glob("*/properties")) if node is not None else []:
            with contextlib.suppress(OSError, ValueError):
                props = dict(
                    (line.partition(" ")[0], line.partition(" ")[2].strip())
                    for line in link.read_text(encoding="utf-8").splitlines()
                )
                target = int(props.get("node_to", -1))
                if target in cpu_nodes:
                    found = cpu_nodes.index(target)
                    break
        out[str(gpu)] = found
    return out


def server_time_zone(environment: dict[str, str]) -> dict:
    """The time zone the server's logs use: its environment's TZ, else /etc/localtime; IANA name, abbreviation and
    UTC offset now (the reference engines' logs and TokenSpeed's print local time)."""
    import zoneinfo

    tz = environment.get("TZ")
    localtime = os.path.realpath("/etc/localtime") if os.path.exists("/etc/localtime") else None
    name = tz.lstrip(":") if tz else None
    if name is None and localtime and "/zoneinfo/" in localtime:
        name = localtime.split("/zoneinfo/", 1)[1]
    now = datetime.datetime.now(datetime.timezone.utc)
    try:
        local = now.astimezone(zoneinfo.ZoneInfo(name)) if name else now.astimezone()
    except (zoneinfo.ZoneInfoNotFoundError, ValueError):
        local = now.astimezone()
    offset = local.utcoffset() or datetime.timedelta(0)
    minutes = int(offset.total_seconds() // 60)
    return {
        "tz_env": tz,
        "localtime": localtime,
        "name": name,
        "abbreviation": local.tzname(),
        "utc_offset": f"{'+' if minutes >= 0 else '-'}{abs(minutes) // 60:02d}:{abs(minutes) % 60:02d}",
        "at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def _argv_value(argv: list[str], flag: str) -> str | None:
    return argv[argv.index(flag) + 1] if flag in argv and argv.index(flag) + 1 < len(argv) else None


def checkpoint_engram_tables(model: Path) -> dict[str, dict]:
    """{layer prefix: {rows, dim, weight, scale}} of a checkpoint's Engram tables (layers.N.engram.embed.weight
    [rows, dim] FP8 and .scale [rows, dim/32]), read from model.safetensors.index.json and the shards' headers."""
    import struct

    index = json.loads((model / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wanted = {k: v for k, v in index["weight_map"].items() if re.fullmatch(r".*engram\.embed\.(weight|scale)", k)}
    tables: dict[str, dict] = {}
    for shard in sorted(set(wanted.values())):
        with (model / shard).open("rb") as source:
            (length,) = struct.unpack("<Q", source.read(8))
            header = json.loads(source.read(length))
        for name, file in wanted.items():
            if file == shard:
                prefix, _, part = name.rpartition(".")
                entry = header[name]
                begin, end = entry["data_offsets"]
                tables.setdefault(prefix, {})[part] = {"shape": entry["shape"], "dtype": entry["dtype"], "bytes": end - begin}
    for prefix, table in tables.items():
        table["rows"], table["dim"] = table["weight"]["shape"]
    return tables


def derive_host_memory_need(record: dict | None, ranks: int) -> dict:
    """HOST_MEMORY_RULE's need of one server from its recipe's --print-argv record (None: no record)."""
    if not record:
        return {"per_rank_bytes": 0, "source": "no recipe record: not derived (give --host-memory-need-bytes)"}
    engine = record.get("engine") or "tokenspeed"
    argv = list(record.get("argv") or [])
    if engine != "tokenspeed":
        return {"per_rank_bytes": 0, "source": f"{engine} recipe: no host need derived (give --host-memory-need-bytes)"}
    parts = {"other_pinned_per_rank": TOKENSPEED_OTHER_PINNED_PER_RANK_BYTES}
    source = "TokenSpeed recipe record: TOKENSPEED_OTHER_PINNED_PER_RANK_BYTES"
    if "--engram-host-table" in argv:
        model = Path(_argv_value(argv, "--model") or _argv_value(argv, "--model-path") or "")
        tables = checkpoint_engram_tables(model)
        tp = int(_argv_value(argv, "--attn-tp-size") or _argv_value(argv, "--tensor-parallel-size")
                 or _argv_value(argv, "--tp-size") or 1)
        layout = _argv_value(argv, "--engram-host-table-layout") or "auto"
        if layout == "auto":
            layout = "sharded" if tp > 1 else "shared"
        per_rank = 0
        for prefix, table in sorted(tables.items()):
            row_bytes = table["dim"] + table["dim"] // 32  # packed FP8 codes + E8M0 scales (deepseek_v41_engram.py)
            rows = -(-table["rows"] // tp) if layout == "sharded" else table["rows"]
            table_bytes = rows * row_bytes
            per_rank += table_bytes if layout == "sharded" else -(-table_bytes // max(ranks, 1))
            parts[f"engram {prefix}"] = {"rows": table["rows"], "dim": table["dim"], "rows_per_rank": rows,
                                         "bytes_per_rank": table_bytes if layout == "sharded" else table_bytes / max(ranks, 1)}
        parts["engram_per_rank"] = per_rank
        parts["engram_layout"], parts["attention_tp"] = layout, tp
        if layout == "shared" and ranks > 1 and _argv_value(argv, "--engram-host-table-alloc") != "cumem":
            parts["engram_shared_files"] = {
                "dir": _argv_value(argv, "--engram-host-table-dir"),
                "tables": [{"table": prefix, "bytes": (table["dim"] + table["dim"] // 32) * table["rows"]}
                           for prefix, table in sorted(tables.items())],
            }
        source = (f"derived: --engram-host-table ({layout}, attention TP {tp}) tables of {model} "
                  "(model.safetensors.index.json, shard headers) + TOKENSPEED_OTHER_PINNED_PER_RANK_BYTES")
    return {"per_rank_bytes": sum(v for k, v in parts.items() if k in ("engram_per_rank", "other_pinned_per_rank")),
            "source": source, "parts": parts}


def _gb(value: float) -> str:
    return f"{value / 1e9:.1f} GB"


def host_memory_margin(margin_bytes: int | None, total: int | None) -> int:
    """The bytes a checked NUMA node (or the host) of MemTotal ``total`` keeps beyond the need (HOST_MEMORY_RULE):
    --host-memory-margin-bytes when given, else HOST_MEMORY_MARGIN_FRACTION of its MemTotal."""
    return int(margin_bytes) if margin_bytes is not None else int(HOST_MEMORY_MARGIN_FRACTION * (total or 0))


def engram_host_table_dirs_check(need: dict, environment: dict[str, str] | None = None,
                                 candidates: tuple[str, ...] = ENGRAM_HOST_TABLE_DIRS,
                                 disk_usage=shutil.disk_usage, device=lambda d: os.stat(d).st_dev) -> dict | None:
    """HOST_MEMORY_RULE's directories of a shared host Engram table's files (need's parts engram_shared_files), as
    TokenSpeed's _host_table_dir picks them, each table in turn on the first directory whose filesystem (``device``)
    still has its bytes plus ENGRAM_HOST_TABLE_DIR_MARGIN_BYTES free (``disk_usage``) after the tables placed before
    it: a check entry {"node": "engram-host-table-dir", "ok", "tables", "free", "reason"}, or None without such
    files."""
    files = (need.get("parts") or {}).get("engram_shared_files")
    if not files:
        return None
    if files.get("dir"):
        dirs = [str(files["dir"])]
    else:
        temporary = (environment or {}).get("TMPDIR") or "/tmp"
        dirs = [*candidates, *([temporary] if temporary not in candidates else [])]
    left: dict[object, int] = {}
    seen: dict[str, int] = {}
    placed = []
    for table in files["tables"]:
        size = int(table["bytes"])
        for directory in dirs:
            if not os.path.isdir(directory) or not os.access(directory, os.W_OK):
                continue
            key = device(directory)
            if key not in left:
                left[key] = int(disk_usage(directory).free)
            seen[directory] = left[key]
            if left[key] >= size + ENGRAM_HOST_TABLE_DIR_MARGIN_BYTES:
                left[key] -= size
                placed.append({**table, "dir": directory})
                break
        else:
            free = ", ".join(f"{d} {_gb(v)}" for d, v in seen.items()) or "none writable"
            return {"node": "engram-host-table-dir", "ok": False, "tables": placed, "candidates": dirs, "free": seen,
                    "reason": f"host-memory: no directory for the shared Engram table {table['table']} file "
                    f"({_gb(size)} + {_gb(ENGRAM_HOST_TABLE_DIR_MARGIN_BYTES)}; free: {free}; "
                    "give --engram-host-table-dir)"}
    return {"node": "engram-host-table-dir", "ok": True, "tables": placed, "candidates": dirs, "free": seen,
            "reason": None}


def host_memory_check(need: dict, memory: dict, gpu_nodes: dict, scope: str, margin_bytes: int | None,
                      table_dirs: dict | None = None) -> dict:
    """HOST_MEMORY_RULE before the spawn: {"status": "ok" | "refused" | "not-checked", "reason", "checks"};
    ``table_dirs``: engram_host_table_dirs_check's entry, refused when not ok."""
    per_gpu = int(need.get("per_rank_bytes") or 0)
    gpus = list(gpu_nodes)
    checks = []
    if per_gpu <= 0:
        return {"status": "not-checked", "reason": "no host-memory need", "checks": checks}

    # GPUs whose NUMA node the KFD topology does not give, or whose node's meminfo was not read
    unknown = sorted(gpu for gpu, node in gpu_nodes.items() if node is None or str(node) not in memory["nodes"])
    if scope == "gpu-node" and unknown:
        # the KFD topology does not say where these GPUs are: only the host is checked
        checks.append({"node": None, "gpus_without_numa_node": unknown, "checked": "host only"})
    if scope == "gpu-node" and not unknown:
        on_node: dict[str, int] = {}
        for gpu, node in gpu_nodes.items():
            on_node[str(node)] = on_node.get(str(node), 0) + 1
        for node, count in sorted(on_node.items()):
            row = memory["nodes"].get(node) or {}
            have, keep = int(row.get("available") or 0), host_memory_margin(margin_bytes, row.get("MemTotal"))
            ok = have >= count * per_gpu + keep
            checks.append({"node": node, "ranks": count, "available": have, "need": count * per_gpu, "margin": keep, "ok": ok})
            if not ok:
                return {"status": "refused", "checks": checks,
                        "reason": f"host-memory: node {node} available {_gb(have)} < need {count}x {_gb(per_gpu)} "
                        f"+ margin {_gb(keep)} (MemFree {_gb(row.get('MemFree') or 0)})"}
    host = memory.get("host") or {}
    if host.get("MemAvailable") is None:
        checks.append({"node": "host", "checked": "no MemAvailable read (proc root without meminfo)"})
    else:
        have, keep = int(host.get("MemAvailable") or 0), host_memory_margin(margin_bytes, host.get("MemTotal"))
        ok = have >= len(gpus) * per_gpu + keep
        checks.append({"node": "host", "ranks": len(gpus), "available": have, "need": len(gpus) * per_gpu,
                       "margin": keep, "ok": ok})
        if not ok:
            return {"status": "refused", "checks": checks,
                    "reason": f"host-memory: host MemAvailable {_gb(have)} < need {len(gpus)}x {_gb(per_gpu)} + margin {_gb(keep)}"}
    if table_dirs is not None:
        checks.append(table_dirs)
        if not table_dirs["ok"]:
            return {"status": "refused", "checks": checks, "reason": table_dirs["reason"]}
    return {"status": "ok", "reason": None, "checks": checks}


HOST_MEMORY_CHECK_CLI_RULE = (
    "host-memory-check --emit-json FILE: start's check before the spawn (HOST_MEMORY_RULE), on this host now and with "
    "nothing started: the need from the record's recipe_argv (resolve_host_memory: --host-memory-need-bytes, else "
    "the configuration's server.host_memory_need_bytes when the configuration file still has the record's "
    "config_sha256, else auto), gpu_numa_nodes of --gpus, host_numa_memory, engram_host_table_dirs_check under this "
    "environment with the record's server_env applied, and host_memory_check at --scope and the margin (each setting "
    "from the option, else the configuration, else start's default); exit 76 when refused, else 0 (ok or "
    "not-checked). The memory is this moment's: a start later reads it again"
)


def host_memory_check_of_record(meta: dict, gpus: list[int] | None, scope: str | None, need_bytes: str | None,
                                margin_bytes: int | None, gpu_count: int, topology_root: Path, node_root: Path,
                                proc_root: Path, environment: dict[str, str]) -> dict:
    """host-memory-check (HOST_MEMORY_CHECK_CLI_RULE) of an emitted job's record ``meta`` (emit_job's JSON)."""
    server: dict = {}
    config_note = "no configuration in the record"
    if meta.get("config"):
        path = Path(meta["config"])
        if not path.is_file():
            config_note = f"configuration {path} not found: its server settings not read"
        elif meta.get("config_sha256") and sha256_file(path) != meta["config_sha256"]:
            config_note = f"configuration {path} changed since the emission: its server settings not read"
        else:
            # its server.host_memory_* fields as written (load_serving_config would read amd-tracking's matrix)
            server = json.loads(path.read_text(encoding="utf-8")).get("server") or {}
            config_note = f"configuration {path}"

    def setting(given, field: str, default):
        if given is not None:
            return given, "option"
        if server.get(field) is not None:
            return server[field], "configuration"
        return default, "default"

    need_option, need_from = setting(need_bytes, "host_memory_need_bytes", "auto")
    scope, scope_from = setting(scope, "host_memory_scope", "gpu-node")
    margin, margin_from = setting(margin_bytes, "host_memory_margin_bytes", None)
    if gpus is None:
        gpus = list(range(int(meta.get("gpu_count") or 0)))
    record = meta.get("recipe_argv")
    need = resolve_host_memory(argparse.Namespace(host_memory_need_bytes=need_option, gpu_ids=gpus), record)
    try:
        gpu_nodes = gpu_numa_nodes(topology_root, gpu_count, gpus)
    except (OSError, RuntimeError, ValueError) as error:
        gpu_nodes = {str(gpu): None for gpu in gpus}
        need["gpu_nodes_error"] = f"{type(error).__name__}: {error}"
    memory = host_numa_memory(node_root, proc_root)
    server_env = {**environment, **{k: str(v) for k, v in (meta.get("server_env") or {}).items()}}
    return {
        "rule": HOST_MEMORY_CHECK_CLI_RULE,
        "host_memory_rule": HOST_MEMORY_RULE,
        "settings": {"need": [str(need_option), need_from], "scope": [scope, scope_from],
                     "margin_bytes": [margin, margin_from], "configuration": config_note},
        "need": need,
        "gpus": gpus,
        "ranks": len(gpus),
        "scope": scope,
        "margin_bytes": margin,
        "margin_fraction": None if margin is not None else HOST_MEMORY_MARGIN_FRACTION,
        "gpu_numa_nodes": gpu_nodes,
        "memory": memory,
        "check": host_memory_check(need, memory, gpu_nodes, scope, margin,
                                   engram_host_table_dirs_check(need, server_env)),
    }


def group_resident_bytes(process_group: int, proc_root: Path = Path("/proc")) -> int:
    """RssAnon + RssShmem of the processes of a process group and their descendants (this PID namespace)."""
    pids: set[int] = set()
    for pid in _group_members(process_group, proc_root):
        pids |= set(GPU_ADMISSION.process_tree(pid, proc_root))
    total = 0
    for pid in pids:
        with contextlib.suppress(OSError):
            for line in (proc_root / str(pid) / "status").read_text(encoding="utf-8").splitlines():
                if line.startswith(("RssAnon:", "RssShmem:")):
                    total += int(line.split()[1]) * 1024
    return total


def _group_members(process_group: int, proc_root: Path) -> list[int]:
    """The PIDs (this namespace) whose process group is ``process_group`` (group_members)."""
    return [int(member["pid"]) for member in group_members(process_group, proc_root)]


def startup_exception(log: Path, offset: int) -> str | None:
    """The exception line of the last Python traceback `log` gained after byte `offset`, else None.

    The load-stall watch sees a crashed server as a stalled one (its ranks stop pinning memory): round 0012's
    r12-smoke ranks raised "ValueError: q must be smaller than 2 GiB" and the start was reported as
    host-memory-stalled and re-queued. A traceback since the spawn names the crash."""
    try:
        with log.open("rb") as stream:
            stream.seek(offset)
            text = stream.read().decode("utf-8", errors="replace")
    except OSError:
        return None
    at = text.rfind("Traceback (most recent call last)")
    if at < 0:
        return None
    found = None
    for line in text[at:].splitlines():
        if re.search(r"\b[A-Za-z_][\w.]*(?:Error|Exception|Interrupt): ", line) and not line.lstrip().startswith("File "):
            found = line.strip()
            break
    return (found or "a Python traceback without an exception line")[:400]


class LoadStallWatch:
    """HOST_MEMORY_RULE during the load: fed one observation per readiness poll, says when the load stalls."""

    def __init__(self, need: dict, gpu_nodes: dict, scope: str, margin_bytes: int | None, window: float, deadline: float):
        self.per_gpu = int(need.get("per_rank_bytes") or 0)
        self.gpu_nodes, self.scope, self.margin_bytes = gpu_nodes, scope, margin_bytes
        self.window, self.deadline = window, deadline
        self.history: list[tuple[float, int]] = []
        self.last: dict = {}

    def observe(self, now: float, resident: int, memory: dict) -> str | None:
        """A one-line reason when the load stalls, else None."""
        if self.per_gpu <= 0 or self.window <= 0:
            return None
        self.history.append((now, resident))
        while len(self.history) > 1 and self.history[1][0] <= now - self.window:
            self.history.pop(0)
        start_t, start_rss = self.history[0]
        total = self.per_gpu * len(self.gpu_nodes)
        remaining = total - resident
        self.last = {"t": now, "resident": resident, "remaining": remaining}
        if now - start_t < self.window or remaining <= 0:
            return None
        rate = max(0.0, (resident - start_rss) / (now - start_t))
        left = max(0.0, self.deadline - now)
        self.last.update(rate_bytes_per_s=rate, seconds_left=left)
        if rate * left >= remaining:
            return None
        nodes = sorted({str(n) for n in self.gpu_nodes.values() if n is not None}) if self.scope == "gpu-node" else []
        short = []
        for node in nodes:
            row = memory["nodes"].get(node) or {}
            ranks = sum(1 for n in self.gpu_nodes.values() if str(n) == node)
            still = remaining * ranks / len(self.gpu_nodes)
            keep = host_memory_margin(self.margin_bytes, row.get("MemTotal"))
            if int(row.get("MemFree") or 0) < still + keep:
                short.append(f"node {node} MemFree {_gb(row.get('MemFree') or 0)} < {_gb(still)} to pin + margin {_gb(keep)}")
        if not nodes:
            host = memory.get("host") or {}
            keep = host_memory_margin(self.margin_bytes, host.get("MemTotal"))
            if int(host.get("MemFree") or 0) < remaining + keep:
                short.append(f"host MemFree {_gb(host.get('MemFree') or 0)} < {_gb(remaining)} to pin + margin {_gb(keep)}")
        if not short:
            return None
        return (f"host-memory: load stalled, {'; '.join(short)}; group resident {_gb(resident)} of {_gb(total)} "
                f"growing {rate / 1e6:.0f} MB/s over {self.window:.0f} s, {left:.0f} s to the readiness deadline")


def resolve_host_memory(args: argparse.Namespace, record: dict | None) -> dict:
    """The need (HOST_MEMORY_RULE) of this start, from --host-memory-need-bytes or the recipe record."""
    option = str(getattr(args, "host_memory_need_bytes", None) or "auto")
    ranks = len(args.gpu_ids or [])
    if option == "off":
        return {"per_rank_bytes": 0, "source": "--host-memory-need-bytes off", "checked": False}
    if option != "auto":
        return {"per_rank_bytes": int(option), "source": "--host-memory-need-bytes"}
    try:
        return derive_host_memory_need(record, ranks)
    except (OSError, ValueError, KeyError) as error:
        return {"per_rank_bytes": 0, "source": f"not derived: {type(error).__name__}: {error}"}


def recipe_record_of(summary: dict) -> dict | None:
    """The recipe's --print-argv JSON record from run.json records (recipe_argv), or None."""
    output = str((summary.get("records", {}).get("recipe_argv") or {}).get("output") or "")
    for line in reversed(output.strip().splitlines()):
        with contextlib.suppress(ValueError):
            record = json.loads(line)
            if isinstance(record, dict):
                return record
    return None


class RunInterrupted(Exception):
    pass


def _raise_interrupted(signum, frame) -> None:
    raise RunInterrupted(signal.Signals(signum).name)


def _shell_output(
    command: str, timeout: float = 120.0, environment: dict[str, str] | None = None
) -> dict[str, object]:
    try:
        done = subprocess.run(
            ["bash", "-c", command],
            capture_output=True,
            text=True,
            timeout=timeout,
            env=environment,
        )
        return {"command": command, "rc": done.returncode, "output": done.stdout + done.stderr}
    except subprocess.TimeoutExpired:
        return {"command": command, "rc": None, "output": f"timeout after {timeout} s"}


SERVER_RUN_DIR_ENV = "SERVER_RUN_DIR"
SERVER_RUN_DIR_RULE = (
    "run gives the server command, its --record commands and (run --config, --emit-job) the recipe's --print-argv "
    "record the run's directory as SERVER_RUN_DIR (absolute), not a --server-env word: a recipe may keep logs of its "
    "own processes below it (atom-dspark5-dep8.sh's Mooncake services: <run dir>/mooncake), where serving/keep_point.sh "
    "keeps them with the point; a recipe that does not read it emits and records as before. A --server-env "
    "SERVER_RUN_DIR=... replaces it"
)


def server_environment(args: argparse.Namespace) -> dict[str, str]:
    """os.environ with the --server-env variables applied: what the server command and the --record commands see;
    under run, with the run's directory as SERVER_RUN_DIR first (SERVER_RUN_DIR_RULE)."""
    environment = os.environ.copy()
    run_dir = getattr(args, "run_dir", None)
    if getattr(args, "command", None) == "run" and run_dir is not None:
        environment[SERVER_RUN_DIR_ENV] = str(Path(run_dir).resolve())
    for item in getattr(args, "server_env", None) or []:
        name, _, value = item.partition("=")
        environment[name] = value
    return environment


def _deadline_seconds(deadline_utc: str | None) -> float | None:
    if deadline_utc is None:
        return None
    deadline = datetime.datetime.fromisoformat(deadline_utc.replace("Z", "+00:00"))
    if deadline.tzinfo is None:
        raise ValueError("--deadline-utc needs a time zone, e.g. a trailing Z")
    return deadline.timestamp()


def _stop_client_group(process: subprocess.Popen) -> None:
    """SIGINT, SIGTERM, then SIGKILL the client's own session, reaping its leader in between."""
    for sig, grace in ((signal.SIGINT, 30.0), (signal.SIGTERM, 30.0), (signal.SIGKILL, 5.0)):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            break
        try:
            process.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            continue
        if wait_for_process_group_exit(process.pid, grace):
            break
    process.poll()


SERVER_POLL_SECONDS = 5.0  # how often a running client checks that the server's process group lives
LEASE_GRACE_ENV = "GPU_LEASE_GRACE_FILE"  # gpu-lease's grace file: touching it restarts the lease's idle grace
LEASE_GRACE_REFRESH_SECONDS = 30.0  # how often a running client touches it (the lease stops a job idle for 120 s)
LEASE_GRACE_RULE = (
    "Under gpu-lease (GPU_LEASE_GRACE_FILE in manage_server's environment), every client of run, measured or not, "
    "touches the grace file when it starts and every LEASE_GRACE_REFRESH_SECONDS while it runs (clients run only "
    "after the server answered its readiness URL), so the lease's idle watchdog (0 % busy for 120 s) does not stop "
    "a job whose server is idle while its client post-processes (AIPerf's export and InferenceX's aggregate after "
    "a full profile take minutes at C=1024). It is bounded: only a client with a deadline (--deadline-utc, which "
    "stops it) or a stall watchdog (--stall-seconds, which stops it when no server log grows) refreshes, never past "
    "the deadline; a client with neither is left to the idle watchdog. The client's record says so (lease_grace)."
)


class ServerDied(Exception):
    """The server's process group was gone while a client ran."""


CLIENT_MAX_SECONDS_RULE = (
    "run --client-max-seconds NAME=S: the measured client NAME is stopped (its own process group: SIGTERM, then "
    "SIGKILL) S seconds after it starts, its record says stopped client-max-seconds, and the run goes on to the next "
    "client with the server up; its point is a cut screen (point cut, admissible false), never a full point"
)


class ServerStalled(Exception):
    """No server log grew for --stall-seconds while a client ran."""


# Lines that are not server progress for the stall rule: TokenSpeed's memory watchdog (--memory-watchdog-gib) writes
# a `MemoryWatchdog: status` line every 300 s and dump lines while memory is short from a thread of its own, so they
# keep coming from a hung server (r16-hour1 of dsv41-mi355-c64-384: 35 min, the 1,200 s stall never fired).
STALL_IGNORED_LINE = re.compile(rb"MemoryWatchdog:")
STALL_PARTIAL_LIMIT = 1 << 16  # a line still unterminated after this many bytes counts as growth
# A device fault in a server log (STALL_FAULT_LINE): with --stall-seconds, a log that grows no further for
# STALL_FAULT_SECONDS after it is a stall at once, not after the whole --stall-seconds. amd-tracking's server-job.sh
# stops a server SERVER_JOB_FAULT_WAIT (45 s) after 'Memory access fault' or HSA_STATUS_ERROR only; a HIP library's
# out of memory (`Hip error: 'out of memory'(2) at .../hipblaslt.cpp:414`) left one rank dead and seven spinning in the
# expert exchange for 35 min, holding 8 GPUs (r16-hour1 of dsv41-mi355-c64-384). A fault the server survives (its
# log goes on growing) stops nothing.
STALL_FAULT_LINE = re.compile(rb"Hip error: |hipError[A-Za-z]+|Memory access fault|HSA_STATUS_ERROR")
STALL_FAULT_SECONDS = 45.0


class _LogProgress:
    """The stall rule's view of the server logs: a log grew when it gained a whole line (ended by \\n or \\r, so a
    progress bar counts) that does not match STALL_IGNORED_LINE, or was replaced or truncated. Bytes before the
    watch began are not read."""

    def __init__(self, paths: list[Path]) -> None:
        self.paths = paths
        self.state = {path: (self._size(path), b"") for path in paths}
        self.fault: str | None = None  # the last STALL_FAULT_LINE line read, decoded, at most 400 characters

    @staticmethod
    def _size(path: Path) -> int:
        return path.stat().st_size if path.is_file() else -1

    def grew(self) -> bool:
        grew = False
        for path in self.paths:
            offset, partial = self.state[path]
            size = self._size(path)
            if size < 0:  # gone (or not yet there): a change only when it was there
                grew, self.state[path] = grew or offset >= 0, (-1, b"")
                continue
            if size < offset or offset < 0:  # truncated, replaced by a shorter file, or created
                offset, partial, grew = 0, b"", True
            if size > offset:
                with path.open("rb") as handle:
                    handle.seek(offset)
                    data = handle.read(size - offset)
                offset += len(data)
                *lines, partial = re.split(rb"[\r\n]", partial + data)
                if any(line.strip() and not STALL_IGNORED_LINE.search(line) for line in lines):
                    grew = True
                faults = [line for line in lines if STALL_FAULT_LINE.search(line)]
                if faults:
                    self.fault = faults[-1].strip().decode(errors="replace")[:400]
                if len(partial) > STALL_PARTIAL_LIMIT:
                    partial, grew = b"", True
            self.state[path] = (offset, partial)
        return grew


def _run_client(
    command: str,
    index: int,
    run_dir: Path,
    environment: dict[str, str],
    deadline: float | None,
    server_group: int | None = None,
    stall: tuple[list[Path], float] | None = None,
    max_seconds: float | None = None,
) -> dict[str, object]:
    """Run one client in its own session; on timeout or interruption stop exactly its group. With max_seconds
    (--client-max-seconds), the client is stopped that long after it starts, recorded as stopped
    "client-max-seconds" (before the deadline, which stops it as "deadline"). With
    server_group, a client whose server's process group is gone (the server died) is stopped too, recorded
    as stopped "server-died" with server_died_at, instead of running on to the deadline. With stall (the
    server's logs and --stall-seconds), a client during which no log grew for that long is stopped, recorded
    as stopped "server-stalled" with server_stalled_at and the logs' last growth (_LogProgress: lines matching
    STALL_IGNORED_LINE are not growth); once a log line matched STALL_FAULT_LINE, STALL_FAULT_SECONDS without growth
    (or the stall's own seconds, if fewer) is enough, and the record names the fault line."""
    record: dict[str, object] = {"index": index, "command": command, "started_at": utc_now()}
    grace = _LeaseGrace(os.environ.get(LEASE_GRACE_ENV) or None, deadline, stall is not None)
    cutoff = None if max_seconds is None else time.time() + max_seconds
    cut = cutoff is not None and (deadline is None or cutoff < deadline)  # the client's own limit comes first
    if cut:
        record["client_max_seconds"] = max_seconds
    until = cutoff if cut else deadline
    stdout_path = run_dir / f"client-{index}.stdout.log"
    stderr_path = run_dir / f"client-{index}.stderr.log"
    record.update({"stdout_log": str(stdout_path), "stderr_log": str(stderr_path)})
    with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
        process = subprocess.Popen(
            ["bash", "-c", command],
            stdin=subprocess.DEVNULL,
            stdout=stdout,
            stderr=stderr,
            env=environment,
            start_new_session=True,
        )
        progress, grew_at = (_LogProgress(stall[0]), time.monotonic()) if stall else (None, 0.0)
        grace.refresh()
        try:
            while True:
                timeout = None if until is None else max(0.0, until - time.time())
                if server_group is not None or stall or grace.refreshing:
                    timeout = SERVER_POLL_SECONDS if timeout is None else min(timeout, SERVER_POLL_SECONDS)
                try:
                    record["rc"] = process.wait(timeout=timeout)
                    break
                except subprocess.TimeoutExpired:
                    if until is not None and time.time() >= until:
                        raise
                    grace.refresh()
                    if server_group is not None:
                        # the server leads its own group (start_new_session) as this process's child: reap
                        # it if it exited, or the zombie keeps its group alive
                        _reap_child(server_group)
                    if server_group is not None and not process_group_exists(server_group):
                        record["server_died_at"] = utc_now()
                        raise ServerDied() from None
                    if stall and progress is not None:
                        limit = stall[1] if progress.fault is None else min(stall[1], STALL_FAULT_SECONDS)
                        if progress.grew():
                            grew_at = time.monotonic()
                        elif time.monotonic() - grew_at >= limit:
                            record["server_stalled_at"] = utc_now()
                            record["server_stall"] = {"logs": [str(path) for path in stall[0]],
                                                      "stall_seconds": stall[1],
                                                      "ignored_lines": STALL_IGNORED_LINE.pattern.decode(),
                                                      "silent_seconds": round(time.monotonic() - grew_at, 1)}
                            if progress.fault is not None:
                                record["server_stall"].update(fault_line=progress.fault,
                                                              fault_seconds=STALL_FAULT_SECONDS)
                            raise ServerStalled() from None
        except (subprocess.TimeoutExpired, RunInterrupted, ServerDied, ServerStalled) as error:
            _stop_client_group(process)
            record["rc"] = process.returncode
            record["stopped"] = (
                ("client-max-seconds" if cut else "deadline")
                if isinstance(error, subprocess.TimeoutExpired)
                else "server-died"
                if isinstance(error, ServerDied)
                else "server-stalled"
                if isinstance(error, ServerStalled)
                else str(error)
            )
            record["finished_at"] = utc_now()
            grace.note(record)
            if isinstance(error, RunInterrupted):
                record["interrupted"] = True
                raise RunInterrupted(str(error), record) from error
            return record
    record["finished_at"] = utc_now()
    grace.note(record)
    return record


class _LeaseGrace:
    """LEASE_GRACE_RULE for one client: touch FILE (None: not under gpu-lease, nothing done or recorded) at most every
    LEASE_GRACE_REFRESH_SECONDS while a client bounded by DEADLINE (epoch seconds) or a stall watchdog runs."""

    def __init__(self, path: str | None, deadline: float | None, stalled: bool) -> None:
        self.path, self.deadline = path, deadline
        self.refreshing = path is not None and (deadline is not None or stalled)
        self.refreshes, self.first_at, self.last_at, self.last, self.error = 0, None, None, None, None

    def refresh(self) -> None:
        if not self.refreshing or (self.deadline is not None and time.time() >= self.deadline):
            return
        if self.last is not None and time.monotonic() - self.last < LEASE_GRACE_REFRESH_SECONDS:
            return
        self.last = time.monotonic()
        try:
            Path(self.path).touch(exist_ok=True)
        except OSError as error:
            self.error = f"{type(error).__name__}: {error}"
            return
        self.refreshes += 1
        self.last_at = utc_now()
        self.first_at = self.first_at or self.last_at

    def note(self, record: dict) -> None:
        if self.path is None:
            return
        record["lease_grace"] = {
            "file": self.path,
            "refreshing": self.refreshing,
            "refresh_seconds": LEASE_GRACE_REFRESH_SECONDS,
            "refreshes": self.refreshes,
            "first_refresh_at": self.first_at,
            "last_refresh_at": self.last_at,
            **({"error": self.error} if self.error else {}),
            **({} if self.refreshing else {"reason": "no deadline and no stall watchdog: left to the lease's idle watchdog"}),
        }


def _measure_results(args: argparse.Namespace, name: str) -> list[Path]:
    found: list[Path] = []
    for item in args.measure_result:
        key, _, pattern = item.partition("=")
        if key != name:
            continue
        path = Path(pattern)
        anchor = Path(path.anchor) if path.is_absolute() else Path(".")
        relative = str(path.relative_to(anchor)) if path.is_absolute() else pattern
        found += sorted(match for match in anchor.glob(relative) if match.is_file())
    return found


def _measured_span(results: list[Path]) -> tuple[str, str] | None:
    """The measured span of a run_evalscope_matrix.py run among a client's results (its benchmark.json):
    the first measured ladder's start and the last one's finish; None for any other client."""
    for path in results:
        if path.name != "benchmark.json":
            continue
        try:
            rows = json.loads(path.read_text(encoding="utf-8")).get("results") or []
        except (OSError, ValueError, AttributeError):
            continue
        measured = [
            row
            for row in rows
            if str(row.get("phase", "")).startswith("measured")
            and row.get("started_at")
            and row.get("finished_at")
        ]
        if measured:
            return (
                min(row["started_at"] for row in measured),
                max(row["finished_at"] for row in measured),
            )
    return None


def _run_measured(
    args: argparse.Namespace,
    step: dict,
    index: int,
    environment: dict[str, str],
    deadline: float | None,
    server_group: int,
    stall: tuple[list[Path], float] | None = None,
    max_seconds: float | None = None,
) -> dict[str, object]:
    """measurement_record begin, window start (server group = own), client, window stop, finish."""
    name, command = step["name"], step["command"]
    directory = args.run_dir / "measure" / name
    directory.mkdir(parents=True, exist_ok=True)
    record_file, window_dir = directory / "record.json", directory / "admission"
    gpus = ",".join(str(gpu_id) for gpu_id in args.gpu_ids)
    python, recorder = sys.executable, str(args.measurement_record)
    begin = [
        python,
        recorder,
        "begin",
        str(record_file),
        "--label",
        name,
        "--gpus",
        gpus,
        "--cmd",
        f"{name}={command}",
    ]
    for repo in args.measure_repo:
        begin += ["--repo", repo]
    for tool in [str(Path(__file__).resolve()), str(GPU_ADMISSION_PATH), *args.measure_tool]:
        begin += ["--tool", tool]
    roots = _window_roots(args)
    window = [python, str(GPU_ADMISSION_PATH), "window"]

    def logged(stage: str, argv: list[str]) -> int:
        with (directory / f"{stage}.log").open("w", encoding="utf-8") as log:
            return subprocess.run(
                argv, stdout=log, stderr=subprocess.STDOUT, check=False
            ).returncode

    measured: dict[str, object] = {"measure": name, "dir": str(directory.resolve())}
    measured["record_begin_rc"] = logged("record-begin", begin)
    measured["window_start_rc"] = logged(
        "window-start",
        [
            *window,
            "start",
            "--gpus",
            gpus,
            "--own-pgid",
            str(server_group),
            "--interval",
            str(args.window_interval),
            *roots,
            "--out",
            str(window_dir),
        ],
    )
    client: dict[str, object] = {"index": index, "command": command}
    profile = None
    phase_watch = None
    try:
        if getattr(args, "server_profile", None) and getattr(args, "server_profile_phase", "client") == "profiling":
            phase_watch = _ProfilePhaseWatch(args, name, environment["SERVER_BASE_URL"])
            measured["server_profile"] = phase_watch.record
            phase_watch.start()
        else:
            profile = _server_profile_start(args, name, environment)
        if profile is not None:
            measured["server_profile"] = profile
        if profile is not None and not profile["start"]["ok"]:
            client = {"index": index, "command": command, "rc": None, "skipped": "server-profile-start-failed",
                      "started_at": utc_now(), "finished_at": utc_now()}
        else:
            client = _run_client(command, index, args.run_dir, environment, deadline, server_group, stall, max_seconds)
    except RunInterrupted as interrupted:
        if len(interrupted.args) > 1:
            client = interrupted.args[1]
        raise
    finally:
        if phase_watch is not None:
            phase_watch.finish()
        if profile is not None and profile["start"]["ok"]:
            profile["stop"] = _server_profile().stop(environment["SERVER_BASE_URL"], profile["start"]["output_dir"])
        if measured["window_start_rc"] == 0:
            measured["window_stop_rc"] = logged(
                "window-stop", [*window, "stop", "--out", str(window_dir)]
            )
        verdict_file = window_dir / "verdict.json"
        span = _measured_span(_measure_results(args, name)) if verdict_file.is_file() else None
        if span is not None:
            # A matrix: its points are judged over the measured ladders (MEASURED_SPAN_RULE); the whole
            # window's verdict (warmup ladders and idle included) stays in admission/verdict.json.
            whole = json.loads(verdict_file.read_text(encoding="utf-8"))
            measured["window_admissible"] = whole.get("admissible")
            spanned = GPU_ADMISSION.span_verdict(
                whole, GPU_ADMISSION.read_window(window_dir)[1], *span
            )
            span_dir = directory / "admission-measured"
            span_dir.mkdir(parents=True, exist_ok=True)
            verdict_file = span_dir / "verdict.json"
            verdict_file.write_text(json.dumps(spanned, indent=1) + "\n", encoding="utf-8")
            measured["measured_span"] = {
                "start_utc": span[0],
                "end_utc": span[1],
                "excluded_gaps": spanned["measured_span"]["excluded_gaps"],
                "verdict": str(verdict_file.resolve()),
            }
        finish = [python, recorder, "finish", str(record_file)]
        measured["admissible"] = None
        if verdict_file.is_file():
            finish += ["--admission", str(verdict_file)]
            measured["admissible"] = json.loads(verdict_file.read_text(encoding="utf-8")).get(
                "admissible"
            )
        load_verdict = getattr(args, "load_verdict", None)
        if load_verdict is not None:
            finish += ["--load-admission", str(load_verdict)]
            load_json = json.loads(Path(load_verdict).read_text(encoding="utf-8"))
            measured["load_admissible"] = load_json.get("admissible")
            # The point: this load's window (gap-tolerant by LOAD_WINDOW_RULE), this measurement window
            # (its verdict: sampler gaps judged by SAMPLER_GAP_RULE) and the KV pool against its expected value.
            point = GPU_ADMISSION.point_verdict(
                load_json,
                {
                    name: json.loads(verdict_file.read_text(encoding="utf-8"))
                    if verdict_file.is_file()
                    else None
                },
                getattr(args, "kv_check", None),
                GPU_ADMISSION.read_window(Path(load_verdict).parent)[1],
            )
            point_file = directory / "point-verdict.json"
            point_file.write_text(
                json.dumps(point, indent=1, sort_keys=True) + "\n", encoding="utf-8"
            )
            finish += ["--point-verdict", str(point_file)]
            measured["point"] = _point_summary(name, point)
            measured["point_admissible"] = point["admissible"]
        capacity_file = getattr(args, "capacity_file", None)
        if capacity_file is not None:
            finish += ["--server-capacity", str(capacity_file)]
        for path in _measure_results(args, name):
            finish += ["--result", str(path)]
        note = f"client rc={client.get('rc')}" + (
            f"; stopped: client-max-seconds {client['client_max_seconds']:g} s, a cut screen, never a full point"
            if client.get("stopped") == "client-max-seconds" else ""
        ) + (
            f"; {args.measure_note}" if args.measure_note else ""
        )
        finish += ["--note", note]
        measured["record_finish_rc"] = logged("record-finish", finish)
        if record_file.is_file():
            measured["record"] = str(record_file.resolve())
            measured["record_admissible"] = json.loads(record_file.read_text(encoding="utf-8")).get(
                "admissible"
            )
        client.update(measured)
    return client


def _server_profile():
    """serving/server_profile.py, loaded on first use (run --server-profile)."""
    global SERVER_PROFILE
    if SERVER_PROFILE is None:
        spec = importlib.util.spec_from_file_location("server_profile", SERVER_PROFILE_PATH)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"cannot load the server profile calls: {SERVER_PROFILE_PATH}")
        SERVER_PROFILE = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(SERVER_PROFILE)
    return SERVER_PROFILE


SERVER_PROFILE = None


def _server_profile_dir(args: argparse.Namespace) -> Path:
    given = getattr(args, "server_profile_dir", None)
    return (given if given is not None else args.run_dir / SERVER_PROFILE_DIR).resolve()


class _ProfilePhaseWatch:
    """--server-profile-phase profiling: a thread that watches the measured client's aiperf.log and frames AIPerf's
    profiling phase with the profile calls (SERVER_PROFILE_RULE); finish() stops it and posts a stop still owed."""

    def __init__(self, args: argparse.Namespace, name: str, base_url: str) -> None:
        self.log = args.run_dir / name / "result" / "aiperf_artifacts" / "logs" / "aiperf.log"
        self.base_url, self.activities = base_url, args.server_profile
        self.output_dir = str(_server_profile_dir(args) / name)
        self.record: dict[str, object] = {"phase": "profiling", "activities": [
            x.strip() for x in args.server_profile.split(",") if x.strip()], "output_dir": self.output_dir,
            "aiperf_log": str(self.log), "phase_started": False}
        # a log already there is another start's (a resumed run directory): only what follows it is this client's
        self._stale = self._identity()
        self.record["aiperf_log_skipped_bytes"] = self._stale[1] if self._stale else 0
        self._done = threading.Event()
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._watch, name="server-profile-phase", daemon=True)

    def start(self) -> None:
        self._thread.start()

    _HEAD_BYTES = 4096  # the stale log's first bytes, to tell an appended log from a rewritten one

    def _identity(self) -> tuple[int, int, bytes] | None:
        """(inode, size, first bytes) of the log now; None when there is none."""
        try:
            with self.log.open("rb") as handle:
                return os.fstat(handle.fileno()).st_ino, os.fstat(handle.fileno()).st_size, handle.read(self._HEAD_BYTES)
        except OSError:
            return None

    def _seen(self) -> tuple[bool, bool]:
        try:
            with self.log.open("rb") as handle:
                data = handle.read()
                inode = os.fstat(handle.fileno()).st_ino
        except OSError:
            return False, False
        if self._stale is not None:
            stale_inode, stale_size, stale_head = self._stale
            if inode == stale_inode and len(data) >= stale_size and data[:len(stale_head)] == stale_head:
                data = data[stale_size:]  # appended to the stale log: its old lines are not this client's
        text = data.decode("utf-8", errors="replace")
        return SERVER_PROFILE_PHASE_LINES[0] in text, SERVER_PROFILE_PHASE_LINES[1] in text

    def _step(self) -> bool:
        """Post what the log calls for now; True once nothing is left to post."""
        started, complete = self._seen()
        with self._lock:
            if started and "start" not in self.record:
                self.record["phase_started"] = True
                self.record["start"] = _server_profile().start(self.base_url, self.activities, self.output_dir)
            if complete and self.record.get("start", {}).get("ok") and "stop" not in self.record:
                self.record["stop"] = _server_profile().stop(self.base_url, self.output_dir)
            return "stop" in self.record or ("start" in self.record and not self.record["start"].get("ok"))

    def _watch(self) -> None:
        while not self._done.is_set():
            if self._step():
                return
            self._done.wait(SERVER_PROFILE_PHASE_POLL_SECONDS)

    def finish(self) -> None:
        self._done.set()
        self._thread.join()
        self._step()
        with self._lock:
            if self.record.get("start", {}).get("ok") and "stop" not in self.record:
                self.record["stop"] = _server_profile().stop(self.base_url, self.output_dir)


def _server_profile_start(args: argparse.Namespace, name: str, environment: dict[str, str]) -> dict | None:
    """--server-profile: POST /start_profile into <dir>/<measure name>; None without the option."""
    if not getattr(args, "server_profile", None):
        return None
    start = _server_profile().start(
        environment["SERVER_BASE_URL"], args.server_profile, str(_server_profile_dir(args) / name)
    )
    return {"activities": start["activities"], "output_dir": start["output_dir"], "start": start}


def _window_roots(args: argparse.Namespace) -> list[str]:
    roots = [
        "--gpu-count",
        str(args.window_gpu_count or args.gpu_count),
        "--topology-root",
        str(args.gpu_topology_root),
        "--process-root",
        str(args.gpu_process_root),
        "--proc-root",
        str(args.proc_root),
    ]
    if args.drm_root is not None:
        roots += ["--drm-root", str(args.drm_root)]
    return roots + ["--attribution", _attribution(args)]


def _attribution(args: argparse.Namespace) -> str:
    return getattr(args, "gpu_attribution", None) or "drm-vram"


class LoadRefused(Exception):
    """The server came up, but its load is not one the run may measure (named status in args[0])."""


LOAD_ABORT_AFTER_SECONDS = 3.0  # a tenant joining a load for this long stops the start
AFTER_STOP_SECONDS = 60.0  # placement: how long run waits for the GPUs to have no KFD owner after the stop
START_ATTEMPTS = 3


def _load_window_start(args: argparse.Namespace, record: dict, process_group: int):
    """Open the load window in this process; it stops the server group by the abort rule."""
    directory = args.run_dir / "load-window"
    roots = {
        "topology": args.gpu_topology_root,
        "process": args.gpu_process_root,
        "proc": args.proc_root,
        "drm": args.drm_root or Path("/sys/class/drm"),
    }
    window = GPU_ADMISSION.AdmissionWindow(
        directory,
        list(args.gpu_ids),
        [process_group, *GPU_ADMISSION.own_pgids_from_environment()],
        interval=args.window_interval,
        gpu_count=args.window_gpu_count or args.gpu_count,
        roots=roots,
        abort_pgid=process_group,
        abort_after=LOAD_ABORT_AFTER_SECONDS,
        load=True,
        attribution=_attribution(args),
    )
    window.start()
    record.update(dir=str(directory.resolve()), own_pgid=process_group, started_at=utc_now())
    return window


def _load_window_stop(window, record: dict) -> None:
    if window is None:
        record["admissible"] = None
        return
    verdict = window.stop()
    record["stopped_at"] = utc_now()
    verdict_file = window.out / "verdict.json"
    if window.aborted is not None:
        record["aborted"] = window.aborted
    judgement = GPU_ADMISSION.load_window_judgement(
        verdict, GPU_ADMISSION.read_window(window.out)[1]
    )
    record.update(
        verdict=str(verdict_file.resolve()),
        verdict_sha256=sha256_file(verdict_file),
        admissible=verdict.get("admissible"),
        window=verdict.get("window"),
        violations=len(verdict.get("violations", [])),
        violation_kinds=sorted({str(v.get("kind")) for v in verdict.get("violations", [])}),
        judgement=judgement["status"],
        judgement_reason=judgement.get("reason"),
        foreign_pids=judgement.get("foreign_pids", []),
        tolerated_gaps=judgement.get("tolerated_gaps", [])
        if judgement["status"] == "tolerable"
        else [],
    )


def _server_capacity(args: argparse.Namespace, summary: dict) -> dict:
    logs = [path for path in (args.stdout_log, args.stderr_log) if path is not None]
    capacity = GPU_ADMISSION.server_capacity(logs, args.attention_dp)
    capacity["check"] = GPU_ADMISSION.capacity_check(capacity, args.min_token_capacity)
    path = args.run_dir / "server-capacity.json"
    write_state(path, capacity)
    summary["server_capacity"] = {**capacity, "file": str(path.resolve())}
    return capacity


def _retry_reason(load_window: dict, capacity: dict) -> str | None:
    """Why a start is tried again (None: keep it). A load window that is not admissible only through sampler
    gaps with no foreign process (judgement tolerable, gpu_admission.LOAD_WINDOW_RULE) is kept: its points are
    judged by point_verdict (KV pool against the expected value, measurement windows by their verdicts)."""
    if load_window.get("aborted"):
        return "load-aborted"
    if load_window.get("admissible") is False and load_window.get("judgement") != "tolerable":
        return "load-window-not-admissible"
    if capacity["check"]["status"] == "capacity-below-minimum":
        return "capacity-below-minimum"
    return None


def _set_aside_attempt(args: argparse.Namespace, attempt: int) -> dict[str, str]:
    """Stop the attempt's server and rename its load window, logs and kernel trace directory (PROF_TRACE_OUT of the
    server's environment, which profiling/prof.sh refuses to capture into again) with the attempt number: a traced
    start whose load was aborted otherwise failed its retry on "already exists; archive it before the next capture"
    (r19-trace and r21-trace of run 20261230T144710Z-f9355b889c)."""
    if args.state_file.is_file():
        state = json.loads(args.state_file.read_text(encoding="utf-8"))
        if state.get("status") in ("starting", "running"):
            stop_server(
                argparse.Namespace(
                    state_file=args.state_file,
                    grace_seconds=args.stop_grace_seconds,
                    reason=f"start attempt {attempt} retried",
                    execute=True,
                )
            )
        _reap_child(state.get("pid"))
        if state.get("process_group") is not None:
            wait_for_process_group_exit(int(state["process_group"]), 30.0)
    moved = {}
    trace = server_environment(args).get("PROF_TRACE_OUT")
    for path in (args.run_dir / "load-window", args.stdout_log, args.stderr_log, Path(trace) if trace else None):
        if path is not None and path.exists():
            target = path.with_name(f"{path.name}.attempt-{attempt}")
            path.rename(target)
            moved[str(path)] = str(target)
    return moved


LOAD_WINDOW_EARLIER_RUN_RULE = (
    "a run with --load-window into a run directory that already holds an earlier run's load windows (load-window and "
    "its load-window.attempt-N, a job run again into the same directory) first renames them to "
    "load-window.run-<UTC>[-N] and load-window.run-<UTC>[-N].attempt-N (UTC: when they are set aside), so the new run "
    "writes into a new load-window: a window directory reused in place kept the earlier run's abort.json beside the "
    "new run's verdict (r1-lease-b gR3, run 1's attempt-3 abort.json beside run 2's admissible verdict) and lost the "
    "earlier samples (overwritten), and an attempt's set-aside rename onto the earlier run's load-window.attempt-N "
    "fails; the renames are recorded in run.json load_window_earlier_run"
)


def _set_aside_earlier_run(args: argparse.Namespace) -> dict[str, str]:
    """LOAD_WINDOW_EARLIER_RUN_RULE: rename an earlier run's load windows in args.run_dir aside before this run's
    first start; {old path: new path} (empty when there is none)."""
    found = [path for path in [args.run_dir / "load-window", *sorted(args.run_dir.glob("load-window.attempt-*"))]
             if path.exists() or path.is_symlink()]
    if not found:
        return {}
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    base, count = f"load-window.run-{stamp}", 1
    while any(path.name.startswith(base) for path in args.run_dir.iterdir()):
        count += 1
        base = f"load-window.run-{stamp}-{count}"
    moved = {}
    for path in found:
        target = args.run_dir / (base + path.name.removeprefix("load-window"))
        path.rename(target)
        moved[str(path)] = str(target)
    return moved


SERVER_LOGS_EARLIER_RUN_RULE = (
    "a run whose server logs (--stdout-log, --stderr-log) already exist, a job run again into the same directory, "
    "first renames them and their set-aside attempts (<log>.attempt-N) to <log>.run-<UTC>[-N] and "
    "<log>.run-<UTC>[-N].attempt-N, so the new run's logs hold only its own start: the server appends to its log, and "
    "a resumed start's check_start.py read both starts' KV pools from one appended server.stderr.log "
    "(dsv41-mi355-dep8-rebuild-on-main r3-place's drift-l: 38,334 and 38,500 parents); the renames are recorded in "
    "run.json server_logs_earlier_run"
)


def _set_aside_earlier_logs(args: argparse.Namespace) -> dict[str, str]:
    """SERVER_LOGS_EARLIER_RUN_RULE: rename an earlier run's server logs and their attempts aside before this run's
    first start; {old path: new path} (empty when there is none)."""
    logs = [Path(log) for log in (args.stdout_log, args.stderr_log) if log is not None]
    found = [(log, path) for log in logs
             for path in [log, *sorted(log.parent.glob(log.name + ".attempt-*"))] if path.exists()]
    if not found:
        return {}
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    suffix, count = f".run-{stamp}", 1
    while any(other.name.startswith(log.name + suffix) for log in logs for other in log.parent.iterdir()):
        count += 1
        suffix = f".run-{stamp}-{count}"
    moved = {}
    for log, path in found:
        target = path.with_name(log.name + suffix + path.name.removeprefix(log.name))
        path.rename(target)
        moved[str(path)] = str(target)
    return moved


def _start_with_retries(args: argparse.Namespace, summary: dict, load_window: dict) -> dict:
    """Start the server up to START_ATTEMPTS times; returns the KV capacity of the kept start. An earlier run's server
    logs are first set aside (SERVER_LOGS_EARLIER_RUN_RULE), and with --load-window its load windows in the run
    directory (LOAD_WINDOW_EARLIER_RUN_RULE)."""
    logs = _set_aside_earlier_logs(args)
    if logs:
        summary["server_logs_earlier_run"] = {"moved": logs, "rule": SERVER_LOGS_EARLIER_RUN_RULE}
    if args.load_window:
        earlier = _set_aside_earlier_run(args)
        if earlier:
            summary["load_window_earlier_run"] = {"moved": earlier, "rule": LOAD_WINDOW_EARLIER_RUN_RULE}
    rule = dict(load_window)
    attempts: list[dict] = []
    summary["start_attempts"] = attempts
    for attempt in range(1, START_ATTEMPTS + 1):
        load_window.clear()
        load_window.update(rule)
        windows = []

        def on_spawn(state: dict, windows: list = windows) -> None:
            windows.append(_load_window_start(args, load_window, int(state["process_group"])))

        try:
            try:
                summary["start"] = start_server(args, on_spawn if args.load_window else None)
            finally:
                if args.load_window:
                    _load_window_stop(windows[0] if windows else None, load_window)
        except RuntimeError:
            if not load_window.get("aborted"):
                raise  # a startup failure the load window did not cause
        capacity = _server_capacity(args, summary)
        reason = _retry_reason(load_window, capacity)
        if reason is None or attempt == START_ATTEMPTS:
            return capacity
        attempts.append(
            {
                "attempt": attempt,
                "reason": reason,
                "load_window": {k: v for k, v in load_window.items() if k != "samples"},
                "token_capacity_min_rank": capacity.get("token_capacity_min_rank"),
                "moved": _set_aside_attempt(args, attempt),
            }
        )
    raise AssertionError("unreachable")


def _start_method(args: argparse.Namespace) -> str:
    method = getattr(args, "start_method", "auto") or "auto"
    if method != "auto":
        return method
    return "guarded" if server_environment(args).get("GPU_HOLD_GATE") else "unguarded"


def _tokenspeed_commit(args: argparse.Namespace, summary: dict) -> str | None:
    if getattr(args, "tokenspeed_commit", None):
        return args.tokenspeed_commit
    head = summary.get("records", {}).get("tokenspeed_head") or {}
    output = str(head.get("output") or "").strip()
    return output if head.get("rc") == 0 and re.fullmatch(r"[0-9a-f]{40}", output) else None


def tokenspeed_launcher(environment: dict[str, str]) -> str | None:
    """The launcher whose interpreter imports tokenspeed: PROF_WRAP_BIN when TS_BIN is a profiling wrapper
    (profiling/prof.sh, a bash script that runs PROF_WRAP_BIN under rocprofv3: emit-trace-jobs.sh's traced jobs), else
    TS_BIN. Reading the stamp through prof.sh's own #! interpreter (bash) refused every traced job run with
    --require-tokenspeed-commit (r1-trace). A PROF_WRAP_BIN beside any other TS_BIN is not read: that TS_BIN is the
    launcher."""
    ts_bin = environment.get("TS_BIN")
    if ts_bin and os.path.basename(ts_bin) == "prof.sh" and environment.get("PROF_WRAP_BIN"):
        return environment["PROF_WRAP_BIN"]
    return ts_bin


def installed_tokenspeed_build(ts_bin: str | None) -> dict | None:
    """tokenspeed/install.sh's tokenspeed-build.json (the checkout, HEAD and compiled directories' changes the
    compiled packages were built from) in the purelib of the interpreter TS_BIN's #! line names; None without
    TS_BIN, else {"ts_bin", "stamp", ...the stamp} or a "reason" it could not be read (a build installed before
    install.sh stamped builds has none). Round 0012's r12-smoke could only infer the build commit."""
    if not ts_bin:
        return None
    record: dict = {"ts_bin": ts_bin, "stamp": None}
    try:
        first = Path(ts_bin).read_bytes()[:4096].decode("utf-8", errors="replace").splitlines()[0]
    except (OSError, IndexError):
        return {**record, "reason": "TS_BIN is not readable"}
    if not first.startswith("#!"):
        return {**record, "reason": "TS_BIN has no #! line naming its interpreter"}
    try:
        done = subprocess.run([*shlex.split(first[2:]), "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
                              capture_output=True, text=True, timeout=60)
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        return {**record, "reason": f"TS_BIN's interpreter did not run: {exc}"}
    if done.returncode != 0 or not done.stdout.strip():
        return {**record, "reason": f"TS_BIN's interpreter gave no purelib: {done.stderr.strip()[-300:]}"}
    stamp = Path(done.stdout.strip().splitlines()[-1]) / "tokenspeed-build.json"
    record["stamp"] = str(stamp)
    try:
        return {**record, **json.loads(stamp.read_text(encoding="utf-8"))}
    except FileNotFoundError:
        return {**record, "reason": "no stamp: installed before tokenspeed/install.sh stamped its builds"}
    except (OSError, ValueError) as exc:
        return {**record, "reason": f"stamp not readable: {exc}"}


SOURCE_CHANGES_LISTED = 20  # changed paths listed in tokenspeed_source_check (all are counted)
TREE_CHECK_RULE = (
    "with --require-tokenspeed-commit/--require-clean-tokenspeed: the tokenspeed package is imported from "
    "--tokenspeed-source's checkout (the first PYTHONPATH entry holding tokenspeed/, else the installed build's "
    "checkout), and the installed compiled packages were built at its HEAD or at a commit whose compiled "
    "directories are the same; else the run is refused (run.json tokenspeed_tree_check)"
)


def tokenspeed_source_check(source: Path, commit: str | None, clean: bool) -> dict:
    """The TokenSpeed checkout's HEAD and `git status --porcelain` against a required commit and/or a
    clean tree; status "ok" or "refused" with the reasons."""

    def git(*words: str) -> subprocess.CompletedProcess:
        # --no-optional-locks: status must not refresh the checkout's index, which may belong to a
        # repository the caller only reads (capture-equivalence.sh runs this once per configuration)
        return subprocess.run(
            ["git", "-C", str(source), "--no-optional-locks", *words], capture_output=True, text=True
        )

    reasons = []
    head = git("rev-parse", "HEAD")
    status = git("status", "--porcelain")
    for done in (head, status):
        if done.returncode != 0:
            reasons.append(f"{shlex.join(done.args)} failed: {done.stderr.strip()}")
    head_commit = head.stdout.strip() if head.returncode == 0 else None
    changes = status.stdout.splitlines() if status.returncode == 0 else []
    if commit and head_commit is not None and head_commit != commit:
        reasons.append(f"{source} is at {head_commit}, not {commit}")
    if clean and changes:
        reasons.append(f"{source} has {len(changes)} changed path(s): {changes[:5]}")
    return {
        "source": str(source.resolve()),
        "head": head_commit,
        "required_commit": commit,
        "require_clean": clean,
        "change_count": len(changes),
        "changes": changes[:SOURCE_CHANGES_LISTED],
        "status": "refused" if reasons else "ok",
        "reasons": reasons,
    }


COMPILED_TOKENSPEED = ("tokenspeed-scheduler", "tokenspeed-engine")  # tokenspeed/install.sh's compiled packages


def imported_tree_check(source: Path, entries: list[dict], build: dict | None) -> dict:
    """Whether the server imports the TokenSpeed that --tokenspeed-source names (TREE_CHECK_RULE).

    The Python package `tokenspeed` comes from the first PYTHONPATH entry holding tokenspeed/__init__.py (an
    overlay tree), else from the installed build's checkout (install.sh's editable install, its stamp's
    "checkout"); that checkout must be the source's. The compiled packages always come from the installed build:
    when its stamp's head is not the source's HEAD, the compiled directories must not differ between the two.
    Status "ok", "refused" with the reasons, or "not-applicable" (no ts: a reference engine's recipe). Round 14
    (run 20261207T200931Z-24baf0f98d) checked this by hand in every lane, and a run could pass
    --require-tokenspeed-commit while the system Python imported another tree."""
    top = subprocess.run(["git", "-C", str(source), "--no-optional-locks", "rev-parse", "--show-toplevel", "HEAD"],
                         capture_output=True, text=True)
    record: dict = {"rule": TREE_CHECK_RULE, "source": str(source.resolve()), "provider": None, "provider_checkout": None,
                    "build_checkout": (build or {}).get("checkout"), "build_head": (build or {}).get("head"),
                    "status": "ok", "reasons": []}
    reasons: list[str] = record["reasons"]
    if build is None:
        record["status"] = "not-applicable"
        return record
    if top.returncode != 0:
        reasons.append(f"{source} is not a git checkout: {top.stderr.strip()}")
        record["status"] = "refused"
        return record
    checkout, head = top.stdout.split()
    checkout = str(Path(checkout).resolve())
    overlay = next((entry for entry in entries
                    if entry.get("exists") and (Path(entry["path"]) / "tokenspeed" / "__init__.py").is_file()), None)
    if overlay is not None:
        record.update(provider=f"PYTHONPATH {overlay['path']}", provider_checkout=overlay.get("checkout"))
    else:
        record.update(provider="installed build", provider_checkout=build.get("checkout"))
    provider_checkout = record["provider_checkout"]
    if not provider_checkout:
        reasons.append(f"the tokenspeed package's tree ({record['provider']}) names no git checkout"
                       + (f": {build['reason']}" if overlay is None and build.get("reason") else ""))
    elif str(Path(provider_checkout).resolve()) != checkout:
        reasons.append(f"the server imports tokenspeed from {provider_checkout} ({record['provider']}), "
                       f"not from --tokenspeed-source {checkout}")
    built = build.get("head")
    if not built:
        reasons.append("the installed build has no stamp (tokenspeed/install.sh), so its compiled packages' commit "
                       "is unknown" + (f": {build['reason']}" if build.get("reason") else ""))
    elif built != head:
        compiled = [d for d in build.get("compiled") or COMPILED_TOKENSPEED]
        diff = subprocess.run(["git", "-C", checkout, "--no-optional-locks", "diff", "--quiet", built, head, "--",
                               *compiled], capture_output=True, text=True)
        if diff.returncode != 0:
            reasons.append(f"the compiled packages were built at {built}, whose {', '.join(compiled)} differ from "
                           f"--tokenspeed-source's HEAD {head} (or {built} is not in that checkout): reinstall")
    if build.get("compiled_changes"):
        reasons.append(f"the compiled packages were built from a tree with {len(build['compiled_changes'])} "
                       "uncommitted change(s) in them")
    record["status"] = "refused" if reasons else "ok"
    return record


TREE_CHECK_CLI_RULE = (
    "tree-check: run's own checks of the TokenSpeed to be served, with nothing started: tokenspeed_source_check "
    "(--tokenspeed-source at --require-tokenspeed-commit, clean with --require-clean-tokenspeed) and "
    "imported_tree_check (TREE_CHECK_RULE) over pythonpath_entries(--pythonpath) and installed_tokenspeed_build("
    "tokenspeed_launcher(TS_BIN)); refused, as run refuses (status tokenspeed-source-refused), when the source check "
    "is not ok or the tree check is refused; a tree check not-applicable (no TS_BIN: no compiled TokenSpeed read) is "
    "accepted, as run accepts it, and says so"
)


def tree_check_verdict(source: Path, commit: str | None, clean: bool, pythonpath: str,
                       environment: dict[str, str]) -> dict:
    """tree-check (TREE_CHECK_CLI_RULE): run's tokenspeed_source_check and imported_tree_check of a TokenSpeed
    checkout, over the PYTHONPATH and TS_BIN (``environment``) its server would have; the verdict "accepted" or
    "refused" and every reason, beside each check's record as run.json keeps it."""
    entries = pythonpath_entries(pythonpath)
    build = installed_tokenspeed_build(tokenspeed_launcher(environment))
    check = tokenspeed_source_check(source, commit, clean)
    tree = imported_tree_check(source, entries, build)
    refused = check["status"] != "ok" or tree["status"] == "refused"
    return {
        "rule": TREE_CHECK_CLI_RULE,
        "verdict": "refused" if refused else "accepted",
        "reasons": check["reasons"] + tree["reasons"],
        "tokenspeed_source_check": check,
        "tokenspeed_tree_check": tree,
        "tokenspeed_build": build,
        "pythonpath_entries": entries,
    }


def _kv_capacity(args: argparse.Namespace, summary: dict, capacity: dict) -> dict:
    """The kept start's KV pool against the expected value (gpu_admission.kv_capacity_check)."""
    table = None
    if getattr(args, "kv_table", None) is not None:
        table = json.loads(Path(args.kv_table).read_text(encoding="utf-8"))
    # an entry's served_env guard (the toolkit port's KV_SERVED_ENV_RULE; amd-tracking's own port has none)
    served = {"served_env": server_environment(args)} if hasattr(GPU_ADMISSION, "served_env_meets") else {}
    expected = GPU_ADMISSION.kv_expected(
        table,
        getattr(args, "kv_layout", None),
        _start_method(args),
        _tokenspeed_commit(args, summary),
        getattr(args, "tokenspeed_source", None),
        **served,
    )
    check = GPU_ADMISSION.kv_capacity_check(capacity, expected)
    if hasattr(GPU_ADMISSION, "kv_not_applicable"):  # the toolkit port's KV_REFERENCE_RULE
        check = GPU_ADMISSION.kv_not_applicable(check, getattr(args, "kv_engine", None))
    check["kv_table"] = str(Path(args.kv_table).resolve()) if table is not None else None
    path = args.run_dir / "kv-capacity-check.json"
    write_state(path, check)
    summary["kv_capacity"] = {**check, "file": str(path.resolve())}
    return check


def _point_summary(name: str, point: dict) -> dict:
    kv = point["conditions"]["kv_capacity"]["check"]
    return {
        "measure": name,
        "admissible": point["admissible"],
        "basis": point["basis"],
        "load_window": point["load_window"]["status"],
        "tolerated_gaps": point["tolerated_gaps"],
        "foreign_pids": point["conditions"]["no_foreign_process"]["foreign_pids"],
        "kv_capacity": {
            k: kv.get(k)
            for k in (
                "status",
                "kv_pool_gib_min_rank",
                "expected_gib",
                "tolerance_gib",
                "start_method",
                "tokenspeed_commit",
                "reason",
            )
        },
        "measurement_windows": {
            n: {"admissible": m["admissible"], "kinds": m["kinds"]}
            for n, m in point["measurement_windows"].items()
        },
    }


def _reap_child(pid: object) -> None:
    if not isinstance(pid, int):
        return
    with contextlib.suppress(ChildProcessError):
        os.waitpid(pid, os.WNOHANG)


def pythonpath_entries(pythonpath: str) -> list[dict]:
    """Each non-empty PYTHONPATH entry in order: its path, and for a directory inside a git checkout that
    checkout's top level, HEAD and changed paths (tokenspeed_source_check's fields)."""
    entries = []
    for entry in (part for part in pythonpath.split(os.pathsep) if part):
        path = Path(entry)
        record: dict[str, object] = {"path": entry, "exists": path.is_dir()}
        if path.is_dir():
            top = subprocess.run(
                ["git", "-C", entry, "--no-optional-locks", "rev-parse", "--show-toplevel"],
                capture_output=True,
                text=True,
            )
            if top.returncode == 0:
                check = tokenspeed_source_check(Path(top.stdout.strip()), None, False)
                record.update(
                    checkout=check["source"], head=check["head"], change_count=check["change_count"],
                    changes=check["changes"],
                )
        entries.append(record)
    return entries


def start_otlp_sink(listen: str, run_dir: Path, timeout_seconds: float = 15.0) -> dict:
    """OTLP_SINK_RULE: start serving/otlp_sink.py on LISTEN in its own process group (session), its spans, counters
    and log in RUN_DIR (OTLP_SINK_FILES), and wait until its counters say it listens; a sink that does not is
    stopped and refused (RuntimeError). The record holds the Popen object ("process") for stop_otlp_sink."""
    if not OTLP_SINK_PATH.is_file():
        raise RuntimeError(f"--otlp-sink: no {OTLP_SINK_PATH} beside this manage_server.py (the toolkit's serving/)")
    run_dir.mkdir(parents=True, exist_ok=True)
    files = {name: run_dir / file for name, file in OTLP_SINK_FILES.items()}
    files["stats"].unlink(missing_ok=True)
    command = [sys.executable, str(OTLP_SINK_PATH), "run", "--listen", listen, "--out", str(files["spans"]),
               "--stats", str(files["stats"])]
    with open(files["log"], "ab") as log:
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
    record = {"listen": listen, "endpoint": f"http://{listen}/v1/traces", "pid": process.pid,
              "process_group": process.pid, "command": command, "started_at": utc_now(), "rule": OTLP_SINK_RULE,
              **{name: str(path) for name, path in files.items()}, "process": process}
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline and process.poll() is None:
        try:
            if json.loads(files["stats"].read_text(encoding="utf-8")).get("listening"):
                return record
        except (OSError, ValueError):
            pass
        time.sleep(0.1)
    stopped = stop_otlp_sink(record)
    raise RuntimeError(f"--otlp-sink {listen}: the sink did not listen within {timeout_seconds:g} s (exit "
                       f"{stopped['returncode']}; {files['log']})")


def stop_otlp_sink(record: dict, grace_seconds: float = 10.0) -> dict:
    """Stop a sink start_otlp_sink started: SIGTERM to its group, SIGKILL after GRACE_SECONDS; the record with its
    stop, exit status, whether the group is gone, and the sink's final counters."""
    process = record["process"]
    group = int(record["process_group"])
    if process.poll() is None and process_group_exists(group):
        os.killpg(group, signal.SIGTERM)
    try:
        process.wait(timeout=grace_seconds)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(group, signal.SIGKILL)
        process.wait(timeout=grace_seconds)
    wait_for_process_group_exit(group, grace_seconds)
    out = {k: v for k, v in record.items() if k != "process"}
    out.update(stopped_at=utc_now(), returncode=process.returncode, process_group_empty=not process_group_exists(group))
    with contextlib.suppress(OSError, ValueError):
        out["counters"] = json.loads(Path(record["stats"]).read_text(encoding="utf-8"))
    return out


def label_warmup_points(clients: list[dict], args: argparse.Namespace) -> None:
    """Name the warmup of each measured client's point that did not run the scenario's (the agentx preset's) warmup:
    "warmup" FAST_WARMUP_LABEL for a --fast-warmup-measure, WARMUP_REQUESTS["label"] (per-lane-N) for a
    --warmup-requests-measure NAME=N; other points are left as they are."""
    fast = set(getattr(args, "fast_warmup_measure", None) or [])
    counts = {name: int(n) for name, _, n in
              (item.partition("=") for item in getattr(args, "warmup_requests_measure", None) or [])}
    for client in clients:
        if not client.get("point"):
            continue
        if client.get("measure") in fast:
            client["point"]["warmup"] = FAST_WARMUP_LABEL
        elif client.get("measure") in counts:
            client["point"]["warmup"] = WARMUP_REQUESTS["label"] % counts[client["measure"]]


def client_max_seconds(args: argparse.Namespace) -> dict[str, float]:
    """--client-max-seconds as {measure name: seconds}."""
    return {name: float(s) for name, _, s in
            (item.partition("=") for item in getattr(args, "client_max_seconds", None) or [])}


def label_cut_points(clients: list[dict]) -> None:
    """A measured client stopped by --client-max-seconds is a cut screen: its point says so and is not admissible
    (CLIENT_MAX_SECONDS_RULE)."""
    for client in clients:
        if client.get("stopped") != "client-max-seconds" or not client.get("point"):
            continue
        client["point"]["cut"] = f"client-max-seconds={client.get('client_max_seconds')}"
        client["point"]["admissible"] = False
        client["point_admissible"] = False


def run_job(args: argparse.Namespace) -> dict[str, object]:
    """start + client commands + stop on every exit path; writes run_dir/run.json."""
    if not args.execute:
        return {**start_server(args), "action": "run", "steps": args.steps}
    args.run_dir.mkdir(parents=True, exist_ok=True)
    deadline = _deadline_seconds(args.deadline_utc)
    summary: dict[str, object] = {
        "schema_version": 1,
        "action": "run",
        "run_dir": str(args.run_dir.resolve()),
        "started_at": utc_now(),
        "deadline_utc": args.deadline_utc,
        "records": {},
        "clients": [],
        "selected_clients": list(args.client) or None,
    }
    if getattr(args, "fast_warmup_measure", None):
        summary["fast_warmup"] = {
            **INFX_FAST_WARMUP,
            "label": FAST_WARMUP_LABEL,
            "measures": list(args.fast_warmup_measure),
            "rule": "these measured clients ran InferenceX's fast mode: a screen, never a full InferenceX point",
        }
    if getattr(args, "warmup_requests_measure", None):
        counts = {name: int(n) for name, _, n in (item.partition("=") for item in args.warmup_requests_measure)}
        summary["warmup_requests"] = {
            **{k: WARMUP_REQUESTS[k] for k in ("variable", "option", "preset_requests_per_lane", "source")},
            "measures": counts,
            "labels": {name: WARMUP_REQUESTS["label"] % n for name, n in counts.items()},
            "rule": "these measured clients ran the agentx preset with N warmup requests per lane (not its 10): a "
            "screen, never a full InferenceX point",
        }
    if client_max_seconds(args):
        summary["client_max_seconds"] = {"measures": client_max_seconds(args), "rule": CLIENT_MAX_SECONDS_RULE}
    load_window: dict[str, object] = {
        "enabled": bool(args.load_window),
        "rule": "spawn to readiness, server process group as own; a record of this server counts when "
        "its point verdict does (gpu_admission.LOAD_WINDOW_RULE: this window admissible, or only sampler "
        "gaps with no foreign process, the KV pool as expected and every measurement window admissible)",
    }
    summary["load_window"] = load_window
    # The benchmark tools' own checkout (recipes, serving configurations, this script), as the measured
    # clients' records hold it, so a same-commit check can be made from run.json alone.
    summary["amd_tracking_source"] = {
        k: v
        for k, v in tokenspeed_source_check(REPOSITORY_ROOT, None, False).items()
        if k in ("source", "head", "change_count", "changes", "reasons")
    }
    # A PYTHONPATH the server inherits can shadow the installed TokenSpeed (an overlay tree); record each
    # entry and, for one inside a git checkout, that checkout's HEAD and changes, so a point says what ran.
    summary["pythonpath_entries"] = pythonpath_entries(server_environment(args).get("PYTHONPATH", ""))
    # What the installed compiled packages were built from (their metadata names no commit; tokenspeed/install.sh
    # stamps it), for the ts the recipe starts; None for a recipe that starts no ts.
    summary["tokenspeed_build"] = installed_tokenspeed_build(tokenspeed_launcher(server_environment(args)))
    required_commit = getattr(args, "require_tokenspeed_commit", None)
    if required_commit or getattr(args, "require_clean_tokenspeed", False):
        check = tokenspeed_source_check(
            args.tokenspeed_source, required_commit, bool(args.require_clean_tokenspeed)
        )
        summary["tokenspeed_source_check"] = check
        tree = imported_tree_check(args.tokenspeed_source, summary["pythonpath_entries"], summary["tokenspeed_build"])
        summary["tokenspeed_tree_check"] = tree
        if check["status"] != "ok" or tree["status"] == "refused":
            summary.update(
                status="tokenspeed-source-refused",
                error="; ".join(check["reasons"] + tree["reasons"]),
                stop={"skipped": "not started: TokenSpeed source refused"},
                points=[],
                finished_at=utc_now(),
            )
            write_state(args.run_dir / "run.json", summary)
            return summary
    # --record commands see the server's --server-env (MODEL_PATH, SERVER_PORT, recipe variant), so a recipe's
    # --print-argv record resolves exactly the argv the server is started with.
    record_environment = server_environment(args)
    for item in args.record:
        name, _, command = item.partition("=")
        summary["records"][name] = _shell_output(command, environment=record_environment)
    if args.gpu_processes_command:
        summary["gpu_processes_before"] = _shell_output(args.gpu_processes_command)
    # The recipe's own record of what it starts: HOST_MEMORY_RULE derives the need from it (auto).
    args.recipe_record = recipe_record_of(summary)
    previous = {
        sig: signal.signal(sig, _raise_interrupted) for sig in (signal.SIGINT, signal.SIGTERM)
    }
    status, error = "ok", None
    sink = None
    try:
        if getattr(args, "otlp_sink", None):
            sink = start_otlp_sink(args.otlp_sink, args.run_dir)
            summary["otlp_sink"] = {k: v for k, v in sink.items() if k != "process"}
        capacity = _start_with_retries(args, summary, load_window)
        if load_window.get("aborted"):
            raise LoadRefused("load-aborted", load_window["aborted"])
        if capacity["check"]["status"] in ("capacity-below-minimum", "capacity-unknown"):
            raise LoadRefused(capacity["check"]["status"], capacity["check"])
        if args.load_window:
            if load_window.get("admissible") is None:
                raise LoadRefused("load-window-failed", load_window)
            args.load_verdict = load_window["verdict"]
            args.kv_check = _kv_capacity(args, summary, capacity)
        args.capacity_file = Path(summary["server_capacity"]["file"])
        parsed = urllib.parse.urlsplit(args.health_url)
        environment = os.environ.copy()
        environment["SERVER_BASE_URL"] = f"{parsed.scheme}://{parsed.netloc}"
        environment["MANAGE_SERVER_STATE_FILE"] = str(args.state_file.resolve())
        server_group = int(json.loads(args.state_file.read_text(encoding="utf-8"))["process_group"])
        environment["MANAGE_SERVER_PGID"] = str(server_group)
        environment["MANAGE_SERVER_GPUS"] = ",".join(str(gpu_id) for gpu_id in args.gpu_ids)
        stall_logs = [path for path in (args.stdout_log, args.stderr_log) if path is not None]
        stall = (stall_logs, args.stall_seconds) if getattr(args, "stall_seconds", None) and stall_logs else None
        client_limits = client_max_seconds(args)
        for index, step in enumerate(args.steps):
            command = step["command"]
            if deadline is not None and time.time() >= deadline:
                summary["clients"].append(
                    {
                        "index": index,
                        "command": command,
                        "skipped": "deadline",
                        **({"measure": step["name"]} if step["measure"] else {}),
                    }
                )
                status = "deadline"
                continue
            if step["measure"]:
                record = _run_measured(args, step, index, environment, deadline, server_group, stall,
                                       client_limits.get(step["name"]))
            else:
                record = _run_client(command, index, args.run_dir, environment, deadline, server_group, stall)
            summary["clients"].append(record)
            if record.get("stopped") in ("server-died", "server-stalled"):
                status = str(record["stopped"])
                break
            if record.get("stopped") == "client-max-seconds":
                continue  # stopped as asked; the next client runs
            if record.get("stopped") == "deadline":
                status = "deadline"
            elif record["rc"] != 0:
                status = "client-failed"
                if not args.keep_going:
                    break
    except LoadRefused as refused:
        status, error = refused.args[0], json.dumps(refused.args[1], sort_keys=True)
    except HostMemoryShort as short:
        # host-memory-refused / host-memory-stalled: the caller re-queues (exit HOST_MEMORY_EXIT_STATUS)
        status, error = short.status, short.reason
    except StartupTimeout as timeout:
        # STARTUP_TIMEOUT_RULE: the timeout is the status and error; the stop's failure, if any, beside it
        status, error = "startup-timeout", str(timeout)
        summary["startup_stop"] = {"grace_seconds": STARTUP_STOP_GRACE_SECONDS, "error": timeout.stop_error,
                                   "rule": STARTUP_TIMEOUT_RULE}
    except RunInterrupted as interrupted:
        status, error = "interrupted", f"signal {interrupted.args[0]}"
        if len(interrupted.args) > 1:
            summary["clients"].append(interrupted.args[1])
    except Exception as failure:  # noqa: BLE001 - recorded, then the server is stopped
        status, error = "failed", f"{type(failure).__name__}: {failure}"
    finally:
        # A signal that arrives while the server is being stopped (gpu-lease's follow-up SIGTERM) is
        # recorded, not acted on: the previous handler would end this process mid-stop and leave the
        # server group running with no run.json. The previous handlers come back after run.json.
        late_signals: list[int] = []
        for sig in previous:
            signal.signal(sig, lambda signum, frame: late_signals.append(signum))
        stop_record: dict[str, object] = {"requested_at": utc_now(), "reason": f"run {status}"}
        process_group = None
        if args.state_file.is_file():
            state = json.loads(args.state_file.read_text(encoding="utf-8"))
            process_group = state.get("process_group")
            # a start whose readiness-timeout stop failed (STARTUP_TIMEOUT_RULE) is stopped again here
            live = state.get("status") in ("starting", "running") or (
                state.get("status") == "startup-timeout" and state.get("startup_stop_error")
            )
            if live and process_group is not None:
                try:
                    stop_record["result"] = stop_server(
                        argparse.Namespace(
                            state_file=args.state_file,
                            grace_seconds=args.stop_grace_seconds,
                            reason=f"run {status}",
                            execute=True,
                            traced_stop=_traced_stop_or_none(args),
                        )
                    )
                except Exception as failure:  # noqa: BLE001
                    stop_record["error"] = f"{type(failure).__name__}: {failure}"
            else:
                stop_record["skipped"] = f"server state {state.get('status')}"
        else:
            stop_record["skipped"] = "no state file"
        stop_record["finished_at"] = utc_now()
        if "server_capacity" not in summary and args.stdout_log is not None:
            try:
                _server_capacity(args, summary)
            except Exception as failure:  # noqa: BLE001 - diagnostics only
                summary["server_capacity"] = {"error": f"{type(failure).__name__}: {failure}"}
        if process_group is not None:
            # run started the server leader itself: reap it so its zombie does not keep the group.
            _reap_child(state.get("pid"))
            # workers that outlive the leader (ATOM's) get the stop's grace to exit, not a fixed 10 s; then
            # GROUP_SWEEP_RULE: live members left (the stop failed or was skipped) get SIGTERM, then SIGKILL
            if not wait_for_process_group_exit(int(process_group), max(10.0, args.stop_grace_seconds)):
                sweep = sweep_process_group(int(process_group))
                if sweep is not None:
                    stop_record["group_sweep"] = sweep
            stop_record["process_group"] = process_group
            stop_record["process_group_empty"] = not process_group_exists(int(process_group))
        summary["stop"] = stop_record
        if sink is not None:  # after the server: its exporters' last batches arrive while it drains
            summary["otlp_sink"] = stop_otlp_sink(sink)
        # HOST_MEMORY_RULE's record of the last start attempt (need, NUMA nodes, GPUs' nodes, check, stall) and the
        # server's time zone, which its log timestamps use
        last = getattr(args, "host_memory_last", None) or {}
        summary["host_memory"] = last.get("host_memory")
        if last.get("stall"):
            summary["host_memory"] = {**(summary["host_memory"] or {}), "stall": last["stall"]}
        summary["server_time_zone"] = last.get("server_time_zone") or server_time_zone(server_environment(args))
        summary["gpu_attribution"] = _attribution(args)
        if _attribution(args) == "placement" and process_group is not None:
            # PLACEMENT_RULE: no GPU of the host keeps a KFD owner after our stop; otherwise no point counts.
            roots = {
                "topology": args.gpu_topology_root,
                "process": args.gpu_process_root,
                "proc": args.proc_root,
            }
            after = GPU_ADMISSION.owners_after_stop(
                roots, args.window_gpu_count or args.gpu_count, timeout=AFTER_STOP_SECONDS
            )
            summary["after_stop"] = after
            if not after["clean"]:
                for client in summary["clients"]:
                    if client.get("point"):
                        client["point"]["admissible"] = False
                        client["point"]["after_stop"] = "KFD owners left after the stop"
                        client["point_admissible"] = False
        label_warmup_points(summary["clients"], args)
        label_cut_points(summary["clients"])
        if getattr(args, "server_profile", None):
            summary["server_profile"] = {
                "activities": [x.strip() for x in args.server_profile.split(",") if x.strip()],
                "dir": str(_server_profile_dir(args)),
                "rule": SERVER_PROFILE_RULE,
                "measures": {c["measure"]: c["server_profile"] for c in summary["clients"] if c.get("server_profile")},
            }
        summary["points"] = [c["point"] for c in summary["clients"] if c.get("point")]
        if args.gpu_processes_command:
            summary["gpu_processes_after"] = _shell_output(args.gpu_processes_command)
        if late_signals:
            stop_record["signals_during_stop"] = late_signals
        summary.update({"status": status, "error": error, "finished_at": utc_now()})
        write_state(args.run_dir / "run.json", summary)
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    return summary


# ---- serving configurations (config/serving/<model>/*.json) -> run options / gpu-queue job ----

SERVING_FIELDS = {
    "schema_version",
    "description",
    "model",
    "gpu_count",
    "recipe",
    "recipe_env",
    "served_model_name",
    "server",
    "matrix_defaults",
    "token_corpus",
    "server_env",
    "host_server_env",
    "clients",
}
# server_env / host_server_env of a configuration: the server's environment beyond the RECIPE_* variant
# (e.g. TOKENSPEED_KERNEL_VERBOSE, a draft checkpoint the recipe reads); never what the job itself sets.
RESERVED_SERVER_ENV = {
    "MODEL_PATH",
    "SERVER_HOST",
    "SERVER_PORT",
    "GPU_IDS",
    "HIP_VISIBLE_DEVICES",
    "TS_BIN",
}
# The attention-DP rendezvous follows the job's effective server port (--server-port, else the configuration's).
# Every recipe that sets --dist-init-addr reads DIST_INIT_ADDR with the default 127.0.0.1:31890, the rendezvous of
# the recipes' default server port RECIPE_DEFAULT_PORT (31980), and the engine derives its control-plane port
# cluster upward from that port (TokenSpeed server_args.py PortArgs.init_new: about a dozen ports above it at DP8),
# so two jobs on disjoint GPUs at different server ports would still share the rendezvous. Whenever the effective
# port is not RECIPE_DEFAULT_PORT, and neither the configuration sets DIST_INIT_ADDR nor the job sets
# RECIPE_DIST_INIT_ADDR, the job's server env gets DIST_INIT_ADDR=127.0.0.1:<port + DIST_INIT_PORT_OFFSET>, below
# the server port and its metrics port (+1): a configuration whose own port is away from 31980 gets it with or
# without --server-port. At 31980 nothing changes (the recipes' default is that address).
RECIPE_DEFAULT_PORT = 31980
DIST_INIT_PORT_OFFSET = -90
SERVER_DEFAULTS = {
    "port": 31980,
    "health_path": "/readiness",
    "timeout_seconds": 1800,
    "poll_seconds": 5,
    "stop_grace_seconds": 120,
    "gpu_poll_seconds": 1,
    "gpu_timeout_seconds": 1800,
    "ignore_owner_max_vram_bytes": None,
    "keep_going": True,
    "gpu_count_host": 8,
    "topology_root": "/sys/class/kfd/kfd/topology/nodes",
    "process_root": "/sys/class/kfd/kfd/proc",
    "proc_root": "/proc",
    "window_interval": 0.5,
    "gpu_processes_command": "amd-smi process",
    "min_token_capacity": None,
    "gpu_attribution": "drm-vram",
    # HOST_MEMORY_RULE (null: the option's default; the need is then derived from the recipe record)
    "host_memory_need_bytes": None,
    "host_memory_margin_bytes": None,
    "host_memory_scope": None,
    "host_memory_stall_seconds": None,
    # run --stall-seconds (null: off)
    "stall_seconds": None,
}
# server fields -> the run option (and its default) they set when not null
HOST_MEMORY_OPTIONS = {
    "host_memory_need_bytes": ("--host-memory-need-bytes", "auto"),
    "host_memory_margin_bytes": ("--host-memory-margin-bytes", None),
    "host_memory_scope": ("--host-memory-scope", "gpu-node"),
    "host_memory_stall_seconds": ("--host-memory-stall-seconds", HOST_MEMORY_STALL_SECONDS),
}
CLIENT_KINDS = {"smoke", "snapshot", "matrix", "gsm8k", "vram", "infx-agentic", "aiperf-dataset"}
# Client kinds that run in the EvalScope venv (--client-venv); the others need none.
VENV_CLIENT_KINDS = {"matrix", "gsm8k"}
# infx-agentic: InferenceX's `python3 -m infx.bench agentic` (the AgentX trace replay through AIPerf, then
# InferenceX's own result processing and validation) at one concurrency against the managed server. The
# variables below are InferenceX's runtime defaults (inferencex-e2e/benchmarks/runtime_settings.sh) and the
# single-node, non-power, non-KV-offload point; a client's "env" adds or overrides any of them (for example
# AIPERF_EXTRA_INPUTS, AIPERF_MAX_CONTEXT_LENGTH) except those the job sets (INFX_AGENTIC_JOB_ENV).
INFX_AGENTIC_DEFAULT_ENV = {
    "EVAL_ONLY": "false",
    "IS_MULTINODE": "false",
    "KV_OFFLOADING": "none",
    "ENABLE_AGENTX_POWER": "0",
    "REQUIRE_POWER": "0",
    "AIPERF_EXPERIMENTAL_FAST": "0",
    "AIPERF_USE_DYNAMO_CONV_AWARE_ROUTING": "1",
    "AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID": "false",
    "AIPERF_DYNAMO_SESSION_TIMEOUT_SECONDS": "3600",
    # Warmup can leave bytes unacknowledged past AIPerf's 30 s default (InferenceX recipes set it).
    "AIPERF_HTTP_TCP_USER_TIMEOUT": "900000",
}
# InferenceX's fast mode (inferencex-e2e/infx/bench/agentic/replay.py ReplayConfig.from_env, the same at
# d490919c996b5169a3e9345ae3c64e32ccfba357 and 47e883bb99d2aadd3be6239a3bfa4502adf71612): with
# AIPERF_EXPERIMENTAL_FAST == "1" the replay runs `agentx profile --benchmark-duration 1200` whatever DURATION says
# (FAST_DURATION_S) and adds `--warmup-requests-per-lane 1` (FAST_WARMUP_REQUESTS_PER_LANE); otherwise no warmup
# option is passed and the agentx preset's own warmup runs. Nothing else changes: dataset, lanes, request rate and
# metrics are the same. run --config --client-fast-warmup NAME turns it on for one client, measured as
# NAME + FAST_WARMUP_SUFFIX.
INFX_FAST_WARMUP = {
    "variable": "AIPERF_EXPERIMENTAL_FAST",
    "value": "1",
    "profile_s": 1200,
    "warmup_requests_per_lane": 1,
    "source": "InferenceX inferencex-e2e/infx/bench/agentic/replay.py (FAST_DURATION_S, FAST_WARMUP_REQUESTS_PER_LANE)",
}
FAST_WARMUP_SUFFIX = "-fast-warmup"
FAST_WARMUP_LABEL = "infx-fast"  # the "warmup" of a fast-warmup point in run.json
# Fewer AgentX warmup (cache-pressure) requests per lane through InferenceX's own, unpatched client: its replay
# (inferencex-e2e/infx/bench/agentic/replay.py ReplayConfig.from_env, replay_argv) splits AIPERF_EXTRA_INPUTS on
# whitespace and passes the words after `agentx profile ... --extra-inputs`, so a word that is an agentx option
# becomes that option: AIPERF_EXTRA_INPUTS='ignore_eos:true --warmup-requests-per-lane N' runs the agentx preset
# with N warmup requests per lane in place of its 10 (agentx-harness 1.0.14 inferencex_agentx_mvp.py
# warmup_requests_per_lane). --extra-inputs needs a value before the option: the client's own words when its env
# sets AIPERF_EXTRA_INPUTS, else ignore_eos:true (WARMUP_REQUESTS["placeholder"], which every agentx request carries
# anyway: the preset locks require_ignore_eos). AIPERF_EXPERIMENTAL_FAST stays 0: with it InferenceX adds its own
# --warmup-requests-per-lane 1 and agentx exits "specified multiple times". Nothing else changes: dataset, lanes,
# profile and metrics are InferenceX's. run --config --client-warmup-requests NAME=N runs it as the measured client
# NAME + WARMUP_REQUESTS["suffix"] % N, recorded in run.json (warmup_requests, and "warmup" "per-lane-N" in its
# entry of "points"), which serving/agentx_probe.py (WARMUP_RULE) and serving/reference_table.py read as not the
# scenario's warmup. A configuration's client env may not put an agentx option ("--" word) in AIPERF_EXTRA_INPUTS
# itself: a warmup change is this option, so it is always labelled.
WARMUP_REQUESTS = {
    "variable": "AIPERF_EXTRA_INPUTS",
    "option": "--warmup-requests-per-lane",
    "placeholder": "ignore_eos:true",
    "preset_requests_per_lane": 10,
    "min": 1,
    "max": 9,
    "suffix": "-warmup-%d",
    "label": "per-lane-%d",
    "source": "InferenceX inferencex-e2e/infx/bench/agentic/replay.py (AIPERF_EXTRA_INPUTS -> agentx profile "
    "--extra-inputs WORD...)",
}
INFX_AGENTIC_JOB_ENV = {
    "RESULT_DIR",
    "RESULT_FILENAME",
    "AGENTIC_OUTPUT_DIR",
    "AIPERF_RUNTIME_DIR",
    "AIPERF_SERVER_URL",
    "SERVED_MODEL_NAME",
    "TOKENIZER",
    "MODEL",
    "CONC",
    "DURATION",
    "GPU_COUNT",
}
# model_prefix and precision are the model's own InferenceX values and required; the others default to
# this TokenSpeed tool's framework (tokenspeed), tp = ep = 1, no attention DP and spec_decoding none.
INFX_AGENTIC_FIELDS = {
    "name",
    "kind",
    "concurrency",
    "duration",
    "model_prefix",
    "precision",
    "framework",
    "tp",
    "ep",
    "dp_attention",
    "spec_decoding",
    "env",
    "dataset_revision",
    "agentx_args",
}
# AGENTX_ARGS_RULE: an infx-agentic client's "agentx_args" (a list of words, e.g. ["--prompt-corpus", "sonnet"]: the
# AgentX traces with AIPerf's Shakespeare prompt text, the drift check's fallback traffic, dsv41-mi355-dep8-rebuild-on-
# main r1-drift section 5.2) are appended to the `agentx profile` command InferenceX runs, InferenceX unchanged: the
# job's AIPERF_RUNTIME_DIR/venv/bin/agentx is then a wrapper that runs the real agentx with the words after a
# `profile` command's own (any other command unchanged). The words are recorded in run.json (the client's entry,
# agentx_args) and the wrapper beside the result (<name>.agentx-wrapper.sh). Options InferenceX or this job already
# set (AGENTX_ARGS_OWNED) are refused, as are warmup options (labelled by --client-warmup-requests).
AGENTX_ARGS_OWNED = {"--url", "--model", "--tokenizer", "--concurrency", "--benchmark-duration", "--public-dataset",
                     "--custom-dataset-type", "--input-file", "--output-artifact-dir", "--artifact-dir", "--scenario",
                     "--config", "--server-metrics", "--extra-inputs", "--warmup-requests-per-lane",
                     "--warmup-request-count", "--unsafe-override"}
# aiperf-dataset (AIPERF_DATASET_RULE): AIPerf on a dataset file at one concurrency (the drift check's traffic: a
# WildChat-1M multi_turn file of serving/wildchat_multi_turn.py, r1-drift section 5.1). The agentx
# scenario takes only the AgentX traces (aiperf/common/scenario/inferencex_agentx_mvp.py require_loader, refused
# even with --unsafe-override), so the job runs `aiperf profile` (the same CLI without the agentx scenario) with
# the agentx scenario's request settings written out (chat endpoint, streaming, random seed, server token counts,
# no GPU telemetry; the session's X-Correlation-ID, AIPerf's default session header, carries the gateway's routing
# key: `aiperf profile` has no --use-dynamo-conv-aware-routing / --dynamo-session-timeout-seconds, which InferenceX
# passes only to `agentx profile` and only for dynamo-* frameworks, and refuses them ("Unknown option",
# dsv41-mi355-dep8-rebuild-on-main r2c-place-a), --custom-dataset-type T --input-file F,
# --warmup-request-count of warmup_requests_per_lane x concurrency, and infx-agentic's plumbing: the artifacts in
# <out>/result/aiperf_artifacts, the recipe's metrics endpoint as --server-metrics, the acceptance the point achieved
# (infx-acceptance, <name>.acceptance.json) and INFX_AGENTIC_DEFAULT_ENV's HTTP settings. The file's SHA-256
# (input_sha256, required) is checked before AIPerf starts and recorded with the file in <name>.dataset.json and
# run.json.
AIPERF_DATASET_FIELDS = {"name", "kind", "concurrency", "duration", "input_file", "input_sha256", "dataset_type",
                         "warmup_requests_per_lane", "framework", "env", "extra_inputs", "random_seed"}
AIPERF_DATASET_TYPES = ("multi_turn", "single_turn")
AIPERF_DATASET_DEFAULT_ENV = {
    "AIPERF_HTTP_TCP_USER_TIMEOUT": INFX_AGENTIC_DEFAULT_ENV["AIPERF_HTTP_TCP_USER_TIMEOUT"],
    "AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID":
        INFX_AGENTIC_DEFAULT_ENV["AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID"],
}
SMOKE_TIMEOUT_SECONDS = 120  # a smoke client's curl -m without its own timeout_seconds
# run --config --add-client FILE (ADD_CLIENT_RULE): the drift check (dsv41-mi355-dep8-rebuild-on-main r2c-place-prep)
# serves the C=1024 AgentX configuration with an aiperf-dataset client that configuration does not have.
ADD_CLIENT_RULE = (
    "run --config --add-client FILE: FILE holds one client entry (a JSON object) or a list of them, written as a "
    "serving configuration's clients; they are added after the configuration's own clients (several FILEs in the "
    "order given) and checked with them as load_serving_config checks a configuration's clients (kind, name, the "
    "kind's fields; a name used twice is refused), before --client selects and --client-duration and the other "
    "client options apply. The emitted record's added_clients lists each FILE's path, SHA-256 and entries; the "
    "job header's clients line names them"
)
# Matrix prompt sources: run_evalscope_matrix.py's random-token prompts (the canonical workload of
# SKILL.md) or a prepare_token_corpus.py bank (--token-corpus).
PROMPT_SOURCES = {"random", "token-corpus"}
# The matrix options a model configuration's `workload` defines (config/models/<model>.json).
WORKLOAD_FLAGS = (
    "prompt_tokens",
    "output_tokens",
    "concurrencies",
    "seed",
    "warmup_one_offset",
    "warmup_two_offset",
    "measured_offset",
    "idle_seconds",
)


def kv_table_path_of(model: str) -> Path:
    """The expected-KV table of a model (gpu_admission.kv_expected)."""
    return APP_DIR / "config" / "kv-capacity" / f"{model}.json"


# The toolkit's own kv-capacity tables, which hold the layouts measured with the toolkit (serving/config/kv-capacity/).
TOOLKIT_KV_DIR = Path(__file__).resolve().parent / "config" / "kv-capacity"


def kv_table_and_layout(model: str, recipe: str, recipe_env: dict[str, str]) -> tuple[Path | None, str | None]:
    """The kv-capacity table an emitted job's KV check reads, and the configuration's layout key in it: the
    toolkit's table when it holds the layout, else amd-tracking's (with the layout when it holds one, else
    None); (None, None) without either table."""
    fallback = kv_table_path_of(model)
    for path in (TOOLKIT_KV_DIR / f"{model}.json", fallback):
        if path.is_file():
            layout = GPU_ADMISSION.kv_layout(json.loads(path.read_text(encoding="utf-8")), recipe, recipe_env)
            if layout is not None:
                return path, layout
    return (fallback, None) if fallback.is_file() else (None, None)


def model_config_path(model: str) -> Path:
    return APP_DIR / "config" / "models" / f"{model}.json"


def model_workload_flags(model: str) -> dict:
    """The matrix options of the model configuration's canonical `workload`, by matrix option name."""
    path = model_config_path(model)
    if not path.is_file():
        raise ValueError(f"workload 'model': no model configuration {path}")
    spec = json.loads(path.read_text(encoding="utf-8"))
    workload = spec.get("workload")
    if spec.get("id") != model or not isinstance(workload, dict):
        raise ValueError(f"{path}: model id {model} with a workload object expected")
    offsets = workload.get("warmup_offsets")
    if not (isinstance(offsets, list) and len(offsets) == 2):
        raise ValueError(f"{path}: workload.warmup_offsets must hold the two warmup offsets")
    missing = [
        key
        for key in (
            "prompt_tokens",
            "output_tokens",
            "concurrencies",
            "seed",
            "measured_offset",
            "idle_seconds",
        )
        if key not in workload
    ]
    if missing:
        raise ValueError(f"{path}: workload lacks {missing}")
    return {
        "prompt_tokens": workload["prompt_tokens"],
        "output_tokens": workload["output_tokens"],
        "concurrencies": list(workload["concurrencies"]),
        "seed": workload["seed"],
        "warmup_one_offset": offsets[0],
        "warmup_two_offset": offsets[1],
        "measured_offset": workload["measured_offset"],
        "idle_seconds": workload["idle_seconds"],
    }


def matrix_client_options(config: dict, client: dict) -> dict:
    """A matrix client's options: matrix_defaults, then (workload "model") the model configuration's
    workload, then the client's own `matrix`. Returns the options, the prompt source and the workload
    options the client overrides (none for the canonical workload)."""
    workload = client.get("workload")
    if workload not in (None, "model"):
        raise ValueError(f"{client['name']}: workload must be 'model' or absent, not {workload!r}")
    source = client.get("prompt_source", "random" if workload == "model" else "token-corpus")
    if source not in PROMPT_SOURCES:
        raise ValueError(
            f"{client['name']}: prompt_source {source!r} not in {sorted(PROMPT_SOURCES)}"
        )
    own = client.get("matrix", {})
    flags = dict(config.get("matrix_defaults", {}))
    overrides: list[str] = []
    if workload == "model":
        canonical = model_workload_flags(config["model"])
        flags.update(canonical)
        overrides = sorted(k for k in own if k in canonical and own[k] != canonical[k])
    flags.update(own)
    return {"flags": flags, "prompt_source": source, "workload": workload, "overrides": overrides}


def matrix_flags() -> set[str]:
    """The matrix's own option names: a matrix client in a configuration uses only these."""
    return set(
        re.findall(r'add_argument\(\s*"--([a-z0-9-]+)"', MATRIX_PATH.read_text(encoding="utf-8"))
    )


def load_serving_config(path: Path) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    unknown = set(config) - SERVING_FIELDS
    if config.get("schema_version") != 1 or unknown:
        raise ValueError(
            f"{path}: serving configuration schema 1 expected; unknown fields {sorted(unknown)}"
        )
    for field in ("model", "gpu_count", "recipe", "recipe_env", "served_model_name", "clients"):
        if field not in config:
            raise ValueError(f"{path}: missing {field}")
    if not all(
        re.fullmatch(r"RECIPE_[A-Z0-9_]+", k) and isinstance(v, str)
        for k, v in config["recipe_env"].items()
    ):
        raise ValueError(f"{path}: recipe_env maps RECIPE_* variables to strings")
    server_env = config.setdefault("server_env", {})
    host_env = config.setdefault("host_server_env", [])

    def plain_name(name: object) -> bool:
        return (
            isinstance(name, str)
            and re.fullmatch(r"[A-Z_][A-Z0-9_]*", name) is not None
            and not name.startswith("RECIPE_")
            and name not in RESERVED_SERVER_ENV
        )

    if not (
        isinstance(server_env, dict)
        and all(plain_name(k) and isinstance(v, str) for k, v in server_env.items())
    ):
        raise ValueError(
            f"{path}: server_env maps variables to strings (not RECIPE_*, which are recipe_env, "
            f"nor {sorted(RESERVED_SERVER_ENV)}, which the job sets)"
        )
    if not (
        isinstance(host_env, list)
        and all(plain_name(k) for k in host_env)
        and len(set(host_env)) == len(host_env)
        and not set(host_env) & set(server_env)
    ):
        raise ValueError(
            f"{path}: host_server_env lists distinct variable names that server_env does not set"
        )
    server = {**SERVER_DEFAULTS, **config.get("server", {})}
    if set(server) - set(SERVER_DEFAULTS):
        raise ValueError(
            f"{path}: unknown server fields {sorted(set(server) - set(SERVER_DEFAULTS))}"
        )
    config["server"] = server
    if server["gpu_attribution"] == "placement" and config["gpu_count"] != server["gpu_count_host"]:
        raise ValueError(
            f"{path}: server.gpu_attribution placement needs every GPU of the host "
            f"(gpu_count {config['gpu_count']} of gpu_count_host {server['gpu_count_host']}); use drm-vram"
        )
    check_config_clients(path, config)
    return config


def check_config_clients(path, config: dict) -> None:
    """Refuse a malformed client entry of a serving configuration (ValueError naming ``path``): kind and name, a name
    used twice, each kind's fields. load_serving_config's check, and run --config --add-client's (ADD_CLIENT_RULE)."""
    allowed = matrix_flags()
    names: set[str] = set()
    for client in config["clients"]:
        if client.get("kind") not in CLIENT_KINDS or not re.fullmatch(
            r"[A-Za-z0-9._-]+", str(client.get("name"))
        ):
            raise ValueError(
                f"{path}: client needs name and kind in {sorted(CLIENT_KINDS)}: {client}"
            )
        if client["name"] in names:
            raise ValueError(f"{path}: client name {client['name']} used twice")
        names.add(client["name"])
        if client["kind"] == "matrix":
            try:
                flags = matrix_client_options(config, client)["flags"]
            except ValueError as error:
                raise ValueError(f"{path}: {error}") from None
            bad = {key for key in flags if key.replace("_", "-") not in allowed}
            owned = {
                "evalscope_bin",
                "url",
                "model_name",
                "tokenizer_path",
                "output_root",
                "server_command_file",
                "token_corpus",
                "execute",
            } & set(flags)
            if bad or owned:
                raise ValueError(
                    f"{path}: {client['name']}: not matrix options {sorted(bad)}; "
                    f"set by the job {sorted(owned)}"
                )
        if client["kind"] == "infx-agentic":
            problem = infx_agentic_problem(client)
            if problem:
                raise ValueError(f"{path}: {client['name']}: {problem}")
        if client["kind"] == "aiperf-dataset":
            problem = aiperf_dataset_problem(client)
            if problem:
                raise ValueError(f"{path}: {client['name']}: {problem}")
        timeout = client.get("timeout_seconds", SMOKE_TIMEOUT_SECONDS)
        if client["kind"] == "smoke" and not (isinstance(timeout, int) and timeout > 0):
            raise ValueError(f"{path}: {client['name']}: timeout_seconds is a positive integer")
        revision = client.get("dataset_revision")
        if revision is not None and (
            client["kind"] not in ("gsm8k", "infx-agentic") or not re.fullmatch(r"[0-9a-f]{40}", str(revision))
        ):
            raise ValueError(
                f"{path}: {client['name']}: dataset_revision is a gsm8k or infx-agentic client's full 40-hex dataset commit"
            )
        if client["kind"] in ("matrix", "gsm8k") and not client.get("measure", True):
            raise ValueError(f"{path}: {client['name']}: matrix and gsm8k clients are measured")


def add_config_clients(config: dict, files) -> tuple[dict, list[dict]]:
    """run --config --add-client FILE... (ADD_CLIENT_RULE): the configuration with each FILE's client entries after its
    own, checked by check_config_clients, and the added_clients record (path, sha256, clients) of each FILE."""
    if not files:
        return config, []
    clients, added = list(config["clients"]), []
    for file in files:
        path = Path(os.path.abspath(file))
        try:
            entries = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise ValueError(f"--add-client {file}: not a readable JSON file ({error})") from None
        entries = [entries] if isinstance(entries, dict) else entries
        if not (isinstance(entries, list) and entries and all(isinstance(e, dict) for e in entries)):
            raise ValueError(f"--add-client {file}: one client entry (a JSON object) or a non-empty list of them")
        clients += entries
        added.append({"file": str(path), "sha256": sha256_file(path), "clients": entries})
    merged = {**config, "clients": clients}
    check_config_clients(f"--add-client {' '.join(str(f) for f in files)}", merged)
    return merged, added


def infx_agentic_problem(client: dict) -> str | None:
    """Why an infx-agentic client entry is malformed, or None."""
    unknown = set(client) - INFX_AGENTIC_FIELDS
    if unknown:
        return f"unknown infx-agentic fields {sorted(unknown)} (allowed {sorted(INFX_AGENTIC_FIELDS)})"
    for field in ("concurrency", "duration", "tp", "ep"):
        value = client.get(field, 1 if field in ("tp", "ep") else None)
        if not (isinstance(value, int) and not isinstance(value, bool) and value > 0):
            return f"{field} is a positive integer"
    for field, variable in (("model_prefix", "MODEL_PREFIX"), ("precision", "PRECISION")):
        if not isinstance(client.get(field), str) or not client[field]:
            return f"{field} (InferenceX {variable}, the model's own value) is required"
    env = client.get("env", {})
    if not (isinstance(env, dict) and all(isinstance(k, str) and isinstance(v, str) for k, v in env.items())):
        return "env maps variable names to strings"
    owned = sorted(set(env) & INFX_AGENTIC_JOB_ENV)
    if owned:
        return f"env sets {owned}, which the job sets"
    if INFX_FAST_WARMUP["variable"] in env:
        return (f"env sets {INFX_FAST_WARMUP['variable']}: InferenceX's fast mode is run --client-fast-warmup NAME, "
                "which labels the point")
    options = [word for word in env.get(WARMUP_REQUESTS["variable"], "").split() if word.startswith("--")]
    if options:
        return (f"env {WARMUP_REQUESTS['variable']} passes agentx options {options}: InferenceX splices its words into "
                "`agentx profile --extra-inputs`, so an option there changes the run unlabelled; fewer warmup "
                "requests per lane are run --client-warmup-requests NAME=N, which labels the point")
    words = client.get("agentx_args")
    if words is not None:
        if not (isinstance(words, list) and words and all(isinstance(w, str) and w for w in words)):
            return "agentx_args is a non-empty list of words (AGENTX_ARGS_RULE)"
        owned = sorted({w.split("=", 1)[0] for w in words} & AGENTX_ARGS_OWNED)
        if owned:
            return f"agentx_args sets {owned}, which InferenceX or the job sets (AGENTX_ARGS_RULE)"
    return None


def aiperf_dataset_problem(client: dict) -> str | None:
    """Why an aiperf-dataset client entry is malformed, or None (AIPERF_DATASET_RULE)."""
    unknown = set(client) - AIPERF_DATASET_FIELDS
    if unknown:
        return f"unknown aiperf-dataset fields {sorted(unknown)} (allowed {sorted(AIPERF_DATASET_FIELDS)})"
    for field in ("concurrency", "duration"):
        value = client.get(field)
        if not (isinstance(value, int) and not isinstance(value, bool) and value > 0):
            return f"{field} is a positive integer"
    lanes = client.get("warmup_requests_per_lane", 1)
    if not (isinstance(lanes, int) and not isinstance(lanes, bool) and lanes >= 0):
        return "warmup_requests_per_lane is a count >= 0 (0: no warmup phase)"
    if not (isinstance(client.get("input_file"), str) and os.path.isabs(client["input_file"])):
        return "input_file is the dataset file's absolute path"
    if not re.fullmatch(r"[0-9a-f]{64}", str(client.get("input_sha256", ""))):
        return "input_sha256 is the dataset file's SHA-256 (64 hex), checked before AIPerf starts"
    if client.get("dataset_type", "multi_turn") not in AIPERF_DATASET_TYPES:
        return f"dataset_type is one of {list(AIPERF_DATASET_TYPES)}"
    if not isinstance(client.get("random_seed", 42), int):
        return "random_seed is an integer"
    if not isinstance(client.get("extra_inputs", "ignore_eos:true"), str):
        return "extra_inputs is AIPerf's --extra-inputs words, one string"
    env = client.get("env", {})
    if not (isinstance(env, dict) and all(isinstance(k, str) and isinstance(v, str) for k, v in env.items())):
        return "env maps variable names to strings"
    return None


def agentx_wrapper(words: list[str]) -> str:
    """The AIPERF_RUNTIME_DIR/venv/bin/agentx of a client with agentx_args (AGENTX_ARGS_RULE): `profile` runs the real
    agentx (agentx.real beside it) with ``words`` after its own arguments; any other command unchanged."""
    extra = " ".join(shlex.quote(w) for w in words)
    return ("#!/usr/bin/env bash\n# manage_server.py AGENTX_ARGS_RULE: agentx profile with the client's agentx_args\n"
            'real="$(dirname "$0")/agentx.real"\n'
            f'if [ "${{1:-}}" = profile ]; then exec "$real" "$@" {extra}; fi\nexec "$real" "$@"\n')


def aiperf_dataset_command(
    client: dict,
    *,
    out: Path,
    inferencex: Path,
    served: str,
    model_path: Path,
    metrics_url: str | None,
    client_python: Path | None = None,
) -> tuple[str, dict[str, str], dict]:
    """The bash command of one aiperf-dataset client, the variables it sets and its dataset record
    (AIPERF_DATASET_RULE). ``client_python`` (--agentic-python): the aiperf beside that python instead of PATH's."""
    q = shlex.quote
    concurrency = client["concurrency"]
    lanes = client.get("warmup_requests_per_lane", 1)
    dataset = {"input_file": client["input_file"], "input_sha256": client["input_sha256"],
               "dataset_type": client.get("dataset_type", "multi_turn")}
    env = {**AIPERF_DATASET_DEFAULT_ENV, **client.get("env", {})}
    artifacts = out / "result" / "aiperf_artifacts"
    words = ["profile", "--url", "$SERVER_BASE_URL", "--model", served, "--tokenizer", str(model_path),
             "--tokenizer-trust-remote-code", "--endpoint-type", "chat", "--streaming",
             "--concurrency", str(concurrency), "--benchmark-duration", str(client["duration"]),
             "--custom-dataset-type", dataset["dataset_type"], "--input-file", dataset["input_file"],
             "--extra-inputs", *client.get("extra_inputs", "ignore_eos:true").split(),
             "--random-seed", str(client.get("random_seed", 42)), "--use-server-token-count", "--no-gpu-telemetry"]
    if lanes:
        words += ["--warmup-request-count", str(lanes * concurrency)]
    if metrics_url:
        words += ["--server-metrics", metrics_url]
    words += ["--output-artifact-dir", str(artifacts)]
    argv = " ".join('"$SERVER_BASE_URL"' if w == "$SERVER_BASE_URL" else q(w) for w in words)
    find = (f"tool={q(str(client_python.parent / 'aiperf'))}" if client_python is not None else
            '{ tool=$(command -v aiperf) || { echo "aiperf-dataset: aiperf is not on PATH (pip install agentx-harness)"'
            ' >&2; exit 4; }; }')
    record = q(json.dumps({"schema_version": 1, **dataset}, sort_keys=True) + "\n")
    assignments = " ".join(f"{name}={q(value)}" for name, value in sorted(env.items()))
    command = (
        f"mkdir -p {q(str(artifacts))} && printf '%s  %s\\n' {q(dataset['input_sha256'])} {q(dataset['input_file'])}"
        f" | sha256sum -c --strict - > {q(str(out / (client['name'] + '.dataset-check.txt')))} 2>&1"
        f" || {{ echo \"aiperf-dataset: {client['name']}: {dataset['input_file']} is not SHA-256"
        f" {dataset['input_sha256']}\" >&2; exit 4; }}"
        f" && printf '%s' {record} > {q(str(out / (client['name'] + '.dataset.json')))}"
        f" && {find} && env {assignments} \"$tool\" {argv} > {q(str(out / 'result' / 'benchmark.log'))} 2>&1"
    )
    if metrics_url:
        command += (
            f" && {q(sys.executable)} {q(str(Path(__file__).resolve()))} infx-acceptance"
            f" --result-dir {q(str(out / 'result'))} --inferencex {q(str(inferencex))}"
            f" --engine {q(client.get('framework', 'tokenspeed'))}"
            f" --output {q(str(out / (client['name'] + '.acceptance.json')))}"
        )
    return command, env, dataset


# AGENTIC_PYTHON_RULE: by default an infx-agentic client runs in the python3 that runs this script, with
# agentx-harness installed into it, which need not hold agentx-harness's own dependency pins
# (dsv41-mi355-c256-1024-vs-vllm-atom r1-vllm-fair: the system Python broke nine of agentx-harness 1.0.14's pins,
# where InferenceX's published job builds a uv venv from its requirements). `run --agentic-python PY` runs the clients
# in that venv instead: the runner, agentx and hf are PY and the agentx and hf beside it (refused at emission when
# either is missing), and each client first writes `PY -m pip freeze` to <client>.client-freeze.txt beside its result,
# so the record names the client's packages.
def agentic_python_problem(python: Path) -> str | None:
    """Why --agentic-python PY cannot run the infx-agentic clients, or None (AGENTIC_PYTHON_RULE)."""
    missing = [str(p) for p in (python, python.parent / "agentx", python.parent / "hf") if not os.access(p, os.X_OK)]
    return f"--agentic-python {python}: not executable: {', '.join(missing)}" if missing else None


def infx_agentic_command(
    client: dict,
    *,
    out: Path,
    inferencex: Path,
    served: str,
    model_path: Path,
    gpu_count: int,
    metrics_url: str | None,
    client_python: Path | None = None,
) -> tuple[str, dict[str, str]]:
    """The bash command of one infx-agentic client and the variables it sets (recorded beside the job).
    ``client_python`` (--agentic-python): a venv's python whose agentx and hf the client runs instead
    (AGENTIC_PYTHON_RULE).

    InferenceX's agentic runner bootstraps its own uv venv unless the running python is the venv's
    (infx/bench/agentic/venv.py Runtime.active). The job instead runs the client in the python3 that runs
    this script, with agentx-harness installed into it: AIPERF_RUNTIME_DIR/venv/bin holds links named
    python, agentx and hf to those executables, and the runner is started through that python link.

    With the client's "dataset_revision" the trace corpus is read at that commit: `infx-dataset-pin` first
    fetches it into the job's Hugging Face cache, points the cache's `main` at it and builds the datasets
    library's cache of it (HF_DATASETS_CACHE, which AIPerf's loader reads offline; <name>.dataset.json records
    both), and the client runs with HF_HUB_OFFLINE=1, so InferenceX's `hf download` and AIPerf's loader, which
    both read `main`, read that commit. Without it they read the Hub's `main` of the day.
    """
    runtime = out / "runtime"
    env = {
        **INFX_AGENTIC_DEFAULT_ENV,
        "MODEL_PREFIX": client["model_prefix"],
        "PRECISION": client["precision"],
        "FRAMEWORK": client.get("framework", "tokenspeed"),
        "TP": str(client.get("tp", 1)),
        "EP_SIZE": str(client.get("ep", 1)),
        "DP_ATTENTION": "true" if client.get("dp_attention") else "false",
        "SPEC_DECODING": client.get("spec_decoding", "none"),
    }
    if metrics_url:
        # The engine's Prometheus endpoint (recipe --metrics-port); InferenceX reads acceptance from it.
        env["AIPERF_SERVER_METRICS_URLS"] = metrics_url
        env["AIPERF_REQUIRED_SERVER_METRIC_PREFIX"] = f"{env['FRAMEWORK']}:"
    env.update(client.get("env", {}))
    env.update(
        {
            "RESULT_DIR": str(out / "result"),
            "RESULT_FILENAME": client["name"],
            "AGENTIC_OUTPUT_DIR": str(out),
            "AIPERF_RUNTIME_DIR": str(runtime),
            "SERVED_MODEL_NAME": served,
            "MODEL": served,
            "TOKENIZER": str(model_path),
            "CONC": str(client["concurrency"]),
            "DURATION": str(client["duration"]),
            "GPU_COUNT": str(gpu_count),
        }
    )
    q = shlex.quote
    venv_bin = runtime / "venv" / "bin"
    # agentx and hf are looked up on the job's PATH when the client starts.
    if client_python is None:
        links = f"ln -sfn {q(sys.executable)} {q(str(venv_bin / 'python'))}" + "".join(
            f' && {{ tool=$(command -v {tool}) || {{ echo "infx-agentic: {tool} is not on PATH'
            f' (pip install agentx-harness)" >&2; exit 4; }}; }} && ln -sfn "$tool" {q(str(venv_bin / tool))}'
            for tool in ("agentx", "hf")
        )
    else:
        # AGENTIC_PYTHON_RULE: the venv's python, agentx and hf, and its packages recorded beside the result
        links = f"ln -sfn {q(str(client_python))} {q(str(venv_bin / 'python'))}" + "".join(
            f" && ln -sfn {q(str(client_python.parent / tool))} {q(str(venv_bin / tool))}" for tool in ("agentx", "hf")
        ) + (
            f" && {q(str(client_python))} -m pip freeze --all"
            f" > {q(str(out / (client['name'] + '.client-freeze.txt')))}"
        )
    if client.get("agentx_args"):
        # AGENTX_ARGS_RULE: the agentx link moves to venv/bin/agentx.real and venv/bin/agentx becomes the wrapper,
        # kept beside the result
        wrapper, kept = venv_bin / "agentx", out / (client["name"] + ".agentx-wrapper.sh")
        links += (
            f" && ln -sfn \"$(readlink {q(str(wrapper))})\" {q(str(venv_bin / 'agentx.real'))} && rm -f {q(str(wrapper))}"
            f" && printf '%s' {q(agentx_wrapper(client['agentx_args']))} > {q(str(wrapper))} && chmod +x {q(str(wrapper))}"
            f" && mkdir -p {q(str(out))} && cp {q(str(wrapper))} {q(str(kept))}"
        )
    assignments = " ".join(f"{name}={q(value)}" for name, value in sorted(env.items()))
    pin = offline = ""
    revision = client.get("dataset_revision")
    if revision:
        pin = (
            f"env {assignments} {q(sys.executable)} {q(str(Path(__file__).resolve()))} infx-dataset-pin"
            f" --inferencex {q(str(inferencex))} --revision {revision}"
            f" --output {q(str(out / (client['name'] + '.dataset.json')))} && "
        )
        offline = " HF_HUB_OFFLINE=1"
    command = (
        f"mkdir -p {q(str(venv_bin))} && {links} && cd {q(str(inferencex / 'inferencex-e2e'))} && {pin}"
        f'env {assignments}{offline} AIPERF_SERVER_URL="$SERVER_BASE_URL" '
        f"{q(str(venv_bin / 'python'))} -m infx.bench agentic"
    )
    if metrics_url:
        # The acceptance the point achieved, beside InferenceX's result (<name>.acceptance.json).
        command += (
            f" && {q(sys.executable)} {q(str(Path(__file__).resolve()))} infx-acceptance"
            f" --result-dir {q(str(out / 'result'))} --inferencex {q(str(inferencex))}"
            f" --engine {q(env['FRAMEWORK'])} --output {q(str(out / (client['name'] + '.acceptance.json')))}"
        )
    return command, env


def infx_dataset_pin(inferencex: Path, revision: str, environ: dict[str, str] | None = None, load=None) -> dict:
    """Fetch the AgentX trace corpus an infx-agentic client replays at `revision` into the Hugging Face cache
    in use and point that cache's `main` at it, so a client run with HF_HUB_OFFLINE=1 reads that commit.

    The corpus is InferenceX's choice for MODEL_PREFIX and WEKA_LOADER_OVERRIDE (infx/bench/agentic/traces.py
    resolve, imported from the checkout). A cache whose `main` already names another commit is refused rather
    than rewritten (a shared cache: give the job its own HF_HOME). Online it builds the datasets library's cache of
    the train split at `revision`; under HF_HUB_OFFLINE it checks that cache instead (INFX_OFFLINE_CACHE_RULE). Raises
    ValueError with the reason. `load` stands in for datasets.load_dataset in tests.
    """
    from huggingface_hub import constants

    environ = os.environ if environ is None else environ
    sys.path.insert(0, str(inferencex / "inferencex-e2e"))
    try:
        from infx.bench.agentic import traces
    finally:
        sys.path.pop(0)
    loader, dataset = traces.resolve(environ.get("MODEL_PREFIX", ""), environ.get("WEKA_LOADER_OVERRIDE") or None)
    offline, main_written = hub_dataset_snapshot(dataset, revision)
    # AIPerf's loader reads the corpus through datasets.load_dataset, which under HF_HUB_OFFLINE reads only the
    # datasets cache (HF_DATASETS_CACHE), never the hub snapshot above: build it at the revision while online
    # (without it every pinned client fails: "Couldn't reach <dataset> on the Hub (OfflineModeIsEnabled)").
    if constants.HF_HUB_OFFLINE:
        cache = infx_offline_datasets_cache(dataset, revision, load)
    else:
        cache = infx_datasets_cache(dataset, revision, load)
    return {"schema_version": 1, "loader": loader, "dataset": dataset, "revision": revision,
            "snapshot": str(offline), "main_written": main_written, "datasets_cache": cache,
            "offline": bool(constants.HF_HUB_OFFLINE)}


INFX_OFFLINE_CACHE_RULE = (
    "infx-dataset-pin under HF_HUB_OFFLINE builds nothing, so it checks the datasets library's cache the client will "
    "read (HF_DATASETS_CACHE in use, datasets.config.HF_DATASETS_CACHE): the train split loaded from it as AIPerf "
    "loads it (datasets.load_dataset, which offline reads the newest cached commit of the dataset whatever revision "
    "it asks, datasets/packaged_modules/cache/cache.py _find_hash_in_cache) must come from the directory named "
    "after the revision, and no directory of another commit may lie beside it (one a later write could make the "
    "newest); otherwise the pin is refused with the cache's path (exit 4). Before, an offline pin checked only the "
    "hub snapshot and recorded datasets_cache null, so a job whose datasets cache lacked the revision passed the "
    "pin and failed in its client")


def infx_offline_datasets_cache(dataset: str, revision: str, load=None) -> str:
    """INFX_OFFLINE_CACHE_RULE: the datasets cache directory of `dataset`'s train split at `revision` that a client
    run under HF_HUB_OFFLINE reads; ValueError naming the cache's path otherwise."""
    import datasets.config

    root = Path(datasets.config.HF_DATASETS_CACHE)
    try:
        directory, _ = hub_datasets_cache(dataset, revision, load)
    except ValueError as error:
        raise ValueError(f"{error}; under HF_HUB_OFFLINE the client reads the datasets cache {root}, which must hold "
                         f"{dataset}'s train split at {revision}: pin it online once with this HF_HOME "
                         f"(INFX_OFFLINE_CACHE_RULE)") from None
    others = sorted(str(path) for path in Path(directory).parent.parent.glob("*/*")
                    if path.is_dir() and path.name != revision)
    if others:
        raise ValueError(f"{dataset}: the datasets cache {root} holds another commit beside {revision} "
                         f"({', '.join(others)}), which an offline load may read; run the client with its own HF_HOME "
                         f"(INFX_OFFLINE_CACHE_RULE)")
    return directory


# HUB_RATE_LIMIT_RULE: with HUB_RATE_LIMIT_RETRIES=N (N > 0; unset or 0, no retry, as before), a hub download that
# fails with HTTP 429 (an unauthenticated IP's API rate limit) is tried again up to N times, each after the wait the
# hub names ("Retry after S seconds"; 60 s when it names none), at most 600 s a wait, each wait said on stderr.
# dsv41-mi355-dep8-feature-ablation r1-data: two pin runs exited 4 on "429 Too Many Requests ... Retry after 209
# seconds", the third, minutes later, went through.
HUB_RATE_LIMIT_MAX_WAIT_S = 600.0


def hub_rate_limited(error: BaseException) -> float | None:
    """The seconds to wait before retrying `error` when it is a hub HTTP 429, else None (HUB_RATE_LIMIT_RULE)."""
    status = getattr(getattr(error, "response", None), "status_code", None)
    text = str(error)
    if status != 429 and not re.search(r"\b429\b.*Too Many Requests|Too Many Requests.*\b429\b", text, re.S):
        return None
    named = re.search(r"Retry after (\d+(?:\.\d+)?) seconds?", text)
    return min(float(named.group(1)) if named else 60.0, HUB_RATE_LIMIT_MAX_WAIT_S)


def hub_dataset_snapshot(dataset: str, revision: str, download=None, sleep=time.sleep) -> tuple[Path, bool]:
    """Fetch the Hugging Face dataset repository `dataset` at `revision` into the hub cache in use (HF_HUB_CACHE)
    and point that cache's `main` at it; under HF_HUB_OFFLINE only an already cached snapshot is accepted. A cache
    whose `main` already names another commit is refused rather than rewritten (a shared cache: give the job its own
    HF_HOME). Returns the snapshot that `main` resolves to offline and whether `main` was written. Raises ValueError
    with the reason. The pins of infx_dataset_pin and gsm8k_dataset_pin. HUB_RATE_LIMIT_RETRIES retries an HTTP 429
    (HUB_RATE_LIMIT_RULE). `download` and `sleep` stand in for snapshot_download and time.sleep in tests."""
    from huggingface_hub import constants
    if download is None:
        from huggingface_hub import snapshot_download as download
    retries_text = os.environ.get("HUB_RATE_LIMIT_RETRIES", "") or "0"
    if not retries_text.isdigit():
        raise ValueError(f"HUB_RATE_LIMIT_RETRIES: a count of retries, not {retries_text!r}")
    retries = int(retries_text)

    # online the download completes the snapshot; under HF_HUB_OFFLINE only a cached one is read
    while True:
        try:
            snapshot = Path(download(dataset, repo_type="dataset", revision=revision,
                                     local_files_only=constants.HF_HUB_OFFLINE))
            break
        except Exception as error:  # the hub's errors (not found, offline, network) as one refusal
            wait = hub_rate_limited(error) if retries > 0 else None
            if wait is None:
                raise ValueError(f"{dataset} at {revision}: {type(error).__name__}: {error}") from None
            retries -= 1
            print(f"manage_server.py: {dataset} at {revision}: the hub's rate limit (HTTP 429); retrying in "
                  f"{wait:g} s ({retries} retries left after it)", file=sys.stderr)
            sleep(wait)
    main = snapshot.parent.parent / "refs" / "main"
    held = main.read_text().strip() if main.is_file() else None
    if held is None:
        main.parent.mkdir(parents=True, exist_ok=True)
        main.write_text(revision)
    elif held != revision:
        raise ValueError(
            f"{dataset}: the cache's main ({main}) names {held}, not {revision}; "
            "run the client with its own HF_HOME"
        )
    offline = Path(download(dataset, repo_type="dataset", local_files_only=True))
    if offline.name != revision:
        raise ValueError(f"{dataset}: offline main resolves to {offline.name}, not {revision}")
    return offline, held is None


def infx_datasets_cache(dataset: str, revision: str, load=None) -> str:
    """Build the datasets library's cache of `dataset` at `revision` (the train split, as AIPerf's Hugging Face
    loader reads it: datasets.load_dataset(name, split="train")) in the HF_DATASETS_CACHE in use, so the
    client's later load under HF_HUB_OFFLINE=1 finds it; returns the cache directory (hub_datasets_cache)."""
    return hub_datasets_cache(dataset, revision, load)[0]


def hub_datasets_cache(dataset: str, revision: str, load=None, config: str | None = None,
                       split: str = "train") -> tuple[str, int | None]:
    """Load `split` of `dataset` (its configuration `config`, when given) at `revision` through
    datasets.load_dataset, as the clients' loaders do: online this builds the datasets library's cache of it in the
    HF_DATASETS_CACHE in use, under HF_HUB_OFFLINE=1 it reads only that cache. Returns the cache directory, which
    datasets names after the hub commit it read, and the split's row count. A directory named otherwise is refused
    (ValueError). `load` stands in for datasets.load_dataset in tests."""
    if load is None:
        from datasets import load_dataset as load
    try:
        built = load(dataset, split=split, revision=revision, **({"name": config} if config else {}))
    except Exception as error:  # the library's and the hub's errors as one refusal
        raise ValueError(f"{dataset} at {revision}: datasets cache: {type(error).__name__}: {error}") from None
    files = [Path(f["filename"]) for f in getattr(built, "cache_files", None) or []]
    if not files:
        raise ValueError(f"{dataset} at {revision}: datasets cache: the load wrote no cache file")
    directory = files[0].parent
    if directory.name != revision:
        raise ValueError(f"{dataset}: the datasets cache {directory} is not the revision {revision}'s")
    return str(directory), getattr(built, "num_rows", None)


def gsm8k_dataset_pin(revision: str, dataset: str = "openai/gsm8k", config: str | None = None,
                      splits: tuple[str, ...] | None = None, load=None) -> dict:
    """Pin the GSM8K dataset a gsm8k client reads at `revision` in the Hugging Face cache in use, so EvalScope's
    load under HF_HUB_OFFLINE=1 reads that commit (GSM8K_PIN_RULE): the hub snapshot with `main` pointed at it
    (hub_dataset_snapshot) and the datasets library's cache of each split EvalScope loads (hub_datasets_cache;
    EvalScope 1.11.1's gsm8k adapter loads subset `main`, eval split `test` and, for its 4 few-shot examples, split
    `train`, through datasets.load_dataset(path, name=subset, split=split, revision=...), evalscope/api/dataset/hub.py
    load_dataset_from_hub). Online the loads build that cache; under HF_HUB_OFFLINE they read it, so an offline pin
    accepts only a cache that already holds every split at the revision. Offline the datasets library reads the
    newest directory of the configuration whatever commit it holds (datasets/packaged_modules/cache/cache.py
    _find_hash_in_cache), so a directory of another commit beside the revision's is refused. Raises ValueError."""
    from huggingface_hub import constants

    config, splits = config or GSM8K_DATASET_CONFIG, splits or GSM8K_DATASET_SPLITS
    snapshot, main_written = hub_dataset_snapshot(dataset, revision)
    caches: dict[str, str] = {}
    rows: dict[str, int | None] = {}
    for split in splits:
        caches[split], rows[split] = hub_datasets_cache(dataset, revision, load, config=config, split=split)
    others = sorted({str(path) for directory in caches.values() for path in Path(directory).parent.parent.glob("*/*")
                     if path.is_dir() and path.name != revision})
    if others:
        raise ValueError(f"{dataset}: the datasets cache holds another commit of {config} beside {revision} "
                         f"({', '.join(others)}), which an offline load may read; run the client with its own HF_HOME")
    return {"schema_version": 1, "dataset": dataset, "config": config, "revision": revision,
            "offline": bool(constants.HF_HUB_OFFLINE), "snapshot": str(snapshot), "main_written": main_written,
            "datasets_cache": caches, "rows": rows}


def gsm8k_dataset_pin_command(revision: str, dataset: str, config: str, output: Path) -> dict:
    """gsm8k-dataset-pin (GSM8K_PIN_RULE): under HF_HUB_OFFLINE the offline pin (gsm8k_dataset_pin), which accepts
    only a complete cache. Online it first checks the cache offline (this command again with HF_HUB_OFFLINE=1) and
    goes to the Hub only when that check refuses, then checks offline once more: the record is the offline check's,
    with "fetched" (whether the Hub was read) and the refusal that sent it there ("check_before")."""
    from huggingface_hub import constants

    if constants.HF_HUB_OFFLINE:
        return gsm8k_dataset_pin(revision, dataset, config)

    def check() -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "gsm8k-dataset-pin", "--dataset", dataset, "--config",
             config, "--revision", revision, "--output", str(output)],
            env={**os.environ, "HF_HUB_OFFLINE": "1"}, text=True, capture_output=True)

    before = check()
    fetched = before.returncode != 0
    record = {}
    if fetched:
        online = gsm8k_dataset_pin(revision, dataset, config)  # online: the Hub once
        after = check()
        if after.returncode != 0:
            raise ValueError(f"the offline check after the fetch refused: {after.stderr.strip()}")
        record["main_written"] = online["main_written"]  # the fetch wrote `main`, not the check after it
    record = {**json.loads(output.read_text()), **record}
    return {**record, "fetched": fetched, "check_before": before.stderr.strip() if fetched else None}


# AIPerf can scrape the same counters twice when vllm-router exposes the engine's metrics.
# Keep InferenceX's totals for the whole export and count each distinct reading once for the engine.
ACCEPTANCE_ENDPOINT_RULE = (
    "accepted_draft_tokens and verifications are InferenceX's reader over every series of the export, so over every "
    "endpoint AIPerf scraped: a router whose /metrics repeats the engine's counters (vllm-router beside the engine "
    "endpoint --server-metrics names) doubles both, and acceptance_length, their ratio, is unchanged. endpoints is the "
    "reader on each endpoint's series alone; engine_accepted_draft_tokens and engine_verifications count each "
    "distinct endpoint reading once, the engine's own counts"
)


def infx_acceptance(result_dir: Path, inferencex: Path, engine: str = "tokenspeed") -> dict:
    """The acceptance length an infx-agentic point achieved, from AIPerf's server_metrics_export.json.

    AL = 1 + accepted draft tokens / verifications over AIPerf's profile window (each counter series'
    stats.total, the increase AIPerf measured), read by InferenceX's own
    infx/results/agentic/spec_decode.py READERS[engine] (for TokenSpeed
    tokenspeed:spec_decode_num_accepted_tokens / tokenspeed:spec_decode_num_drafts), imported from
    the InferenceX checkout. acceptance_length is None, with a reason, when no export or no counter.
    The same reader on each scraped endpoint's series gives `endpoints` and the engine's own counts
    (ACCEPTANCE_ENDPOINT_RULE).
    """
    exports = sorted(result_dir.rglob("server_metrics_export.json"))
    record: dict = {
        "schema_version": 1,
        "engine": engine,
        "source": None,
        "accepted_draft_tokens": None,
        "verifications": None,
        "acceptance_length": None,
        "reason": None,
        "reader": f"{inferencex}/inferencex-e2e/infx/results/agentic/spec_decode.py READERS[{engine!r}]",
        "endpoints": None,
        "engine_accepted_draft_tokens": None,
        "engine_verifications": None,
        "endpoint_rule": ACCEPTANCE_ENDPOINT_RULE,
    }
    if len(exports) != 1:
        record["reason"] = f"expected one server_metrics_export.json under {result_dir}, found {len(exports)}"
        return record
    record["source"] = str(exports[0])
    sys.path.insert(0, str(inferencex / "inferencex-e2e"))
    try:
        from infx.results.agentic.spec_decode import READERS
    finally:
        sys.path.pop(0)
    counters: dict[str, list[tuple[dict[str, str], float]]] = {}
    by_endpoint: dict[str, dict[str, list[tuple[dict[str, str], float]]]] = {}
    for name, metric in (json.loads(exports[0].read_text()).get("metrics") or {}).items():
        for series in metric.get("series") or []:
            total = (series.get("stats") or {}).get("total")
            if total is not None:
                value = (series.get("labels") or {}, float(total))
                counters.setdefault(name.removesuffix("_total"), []).append(value)
                endpoint = by_endpoint.setdefault(str(series.get("endpoint_url") or ""), {})
                endpoint.setdefault(name.removesuffix("_total"), []).append(value)
    reading = READERS[engine](counters)
    if reading is None or not reading[1]:
        record["reason"] = f"no {engine} verification counter (or zero verifications) in the export"
        return record
    accepted, verifications = reading
    endpoints = []
    for url, own in sorted(by_endpoint.items()):
        own_reading = READERS[engine](own)
        if own_reading is not None:
            endpoints.append(
                {"endpoint": url or None, "accepted_draft_tokens": own_reading[0], "verifications": own_reading[1]}
            )
    distinct = {(e["accepted_draft_tokens"], e["verifications"]) for e in endpoints}
    record.update(
        accepted_draft_tokens=accepted,
        verifications=verifications,
        acceptance_length=1.0 + accepted / verifications,
        endpoints=endpoints,
        engine_accepted_draft_tokens=sum(a for a, _ in distinct),
        engine_verifications=sum(v for _, v in distinct),
    )
    return record


def recipe_metrics_url(resolved: dict) -> str | None:
    """http://HOST:PORT/metrics of the recipe's --enable-metrics endpoint, or None without metrics; a reference
    recipe's record names its engine's endpoint itself ("metrics_url")."""
    if resolved.get("metrics_url"):
        return str(resolved["metrics_url"])
    argv = resolved.get("argv") or []
    if "--enable-metrics" not in argv or "--metrics-port" not in argv:
        return None
    host = argv[argv.index("--metrics-host") + 1] if "--metrics-host" in argv else "127.0.0.1"
    return f"http://{host}:{argv[argv.index('--metrics-port') + 1]}/metrics"


def recipe_path(config: dict, root: Path | None = None) -> Path:
    """The configuration's recipe: ROOT/<model>/<recipe> (ROOT: --recipe-root, default amd-tracking's recipes/)."""
    root = (root if root is not None else APP_DIR / "recipes").resolve()
    path = (root / config["model"] / config["recipe"]).resolve()
    if not path.is_file() or path.parent != (root / config["model"]).resolve():
        raise ValueError(f"recipe {config['recipe']} is not a file in {root}/{config['model']}/")
    return path


def derived_dist_init_addr(
    server_port: int | None, config_port: int, server_env: dict[str, str], resolved: dict
) -> str | None:
    """The DIST_INIT_ADDR the job's effective server port (server_port, the --server-port override, else
    config_port) gives it (DIST_INIT_PORT_OFFSET), or None: the effective port is the recipes' default
    RECIPE_DEFAULT_PORT (whose rendezvous is the recipes' default address), the configuration sets DIST_INIT_ADDR,
    the job names the rendezvous itself (RECIPE_DIST_INIT_ADDR=HOST:PORT, which the toolkit's TokenSpeed recipes
    take in place of DIST_INIT_ADDR: so a port block above the server port holds it, where port - 90 may lie
    outside the block), or the recipe's argv has no --dist-init-addr (no attention DP)."""
    effective = server_port or config_port
    if effective == RECIPE_DEFAULT_PORT or "DIST_INIT_ADDR" in server_env:
        return None
    if server_env.get("RECIPE_DIST_INIT_ADDR", "default") != "default":
        return None
    if "--dist-init-addr" not in (resolved.get("argv") or []):
        return None
    port = effective + DIST_INIT_PORT_OFFSET
    if not 1024 <= port <= 65535:
        raise ValueError(
            f"server port {effective}: the derived rendezvous port {port} (server port "
            f"{DIST_INIT_PORT_OFFSET:+d}) is outside 1024-65535"
        )
    return f"127.0.0.1:{port}"


def recipe_print_argv(recipe: Path, server_env: dict[str, str], run_dir: Path | None = None) -> dict:
    """The recipe's own resolution of its variant (bash <recipe> --print-argv; starts nothing); ``run_dir``: the run's
    directory, given as SERVER_RUN_DIR as run gives it to the server (SERVER_RUN_DIR_RULE)."""
    environment = {**os.environ, **({SERVER_RUN_DIR_ENV: str(Path(run_dir).resolve())} if run_dir else {}),
                   **server_env}
    done = subprocess.run(
        ["bash", str(recipe), "--print-argv"], env=environment, capture_output=True, text=True
    )
    if done.returncode != 0:
        raise ValueError(f"recipe {recipe.name} refused {server_env}: {done.stderr.strip()}")
    resolved = json.loads(done.stdout.strip().splitlines()[-1])
    if resolved.get("rejected_at_e8fd096e"):
        raise ValueError(
            f"recipe {recipe.name} ({resolved['layout']}) is rejected by the pinned "
            f"TokenSpeed: {resolved['rejected_at_e8fd096e']}"
        )
    return resolved


# Variables bash itself sets or moves while sourcing a file; not the file's exports.
_SOURCING_NOISE = frozenset({"_", "SHLVL", "PWD", "OLDPWD"})


def env_file_exports(env_files: list[Path]) -> dict[str, str] | None:
    """The variables the job's `set -a; . FILE; set +a` of each --env-file adds or changes over this process's
    environment, in order, as the emitted job sources them; None when bash cannot source them here."""
    if not env_files:
        return {}
    done = subprocess.run(
        ["bash", "-c", 'for f in "$@"; do set -a; . "$f" || exit; set +a; done; env -0', "env-files",
         *(str(path) for path in env_files)],
        env=dict(os.environ), capture_output=True,
    )
    if done.returncode != 0:
        return None
    sourced = dict(item.partition("=")[::2] for item in done.stdout.decode("utf-8", "replace").split("\0") if item)
    return {name: value for name, value in sourced.items()
            if name not in _SOURCING_NOISE and os.environ.get(name) != value}


def env_file_refusal(recipe: Path, server_env: dict[str, str], env_files: list[Path]) -> None:
    """Refuse at emission an --env-file the recipe would refuse at job start: the job sources every --env-file before
    the recipe runs, so the recipe is resolved once more with their exports (a check only; the recorded recipe_argv
    is the plain resolution's). Called after the plain resolution succeeded, so a refusal here is the files'."""
    exports = env_file_exports(env_files)
    if not exports:
        return
    try:
        recipe_print_argv(recipe, {**exports, **server_env})
    except ValueError as error:
        reason = re.sub(r" refused \{.*?\}: ", " refused: ", str(error), count=1, flags=re.S)
        raise ValueError(
            f"--env-file {' '.join(str(path) for path in env_files)}: the job sources it before its recipe, and "
            f"{reason} (a recipe variant is a --recipe-env RECIPE_*=VALUE, e.g. RECIPE_KV_E4M3=on for "
            "TOKENSPEED_DSV41_KV_E4M3=1, not an --env-file export)"
        ) from None


def _matrix_argv(flags: dict) -> list[str]:
    argv: list[str] = []
    for key, value in flags.items():
        flag = "--" + key.replace("_", "-")
        if value is True:
            argv.append(flag)
        elif value is False or value is None:
            continue
        elif isinstance(value, list):
            argv += [flag, *(str(item) for item in value)]
        else:
            argv += [flag, str(value)]
    return argv


# openai/gsm8k on the Hugging Face Hub as the GSM8K clients read it: TokenSpeed's eval configuration names the
# dataset only, so EvalScope resolved `main` at run time (740312ad on 2026-12-07, round 14's r14-corr-ep4 and
# r14-soak-base); pinned so a later run scores the same questions. A gsm8k client's "dataset_revision" overrides it.
GSM8K_DATASET_REVISION = "740312add88f781978c0658806c59bc2815b9866"
# GSM8K_PIN_RULE: a gsm8k client whose eval command reads its one dataset, gsm8k, from the Hugging Face hub
# (--dataset-hub huggingface, a dataset_id in --dataset-args) first runs `manage_server.py gsm8k-dataset-pin` in the
# EvalScope venv's python with the client's own RUNNER_TEMP and HF_HOME (gsm8k_dataset_pin: the Hub at most once, when
# the cache is not already complete), writing <client>.dataset.json in its work directory, then runs EvalScope with
# HF_HUB_OFFLINE=1, so its load reads the pinned cache and never the Hub's API (r2-trace of dsv41-mi355-dep8-token-time
# lost both GSM8K clients to its 429 rate limit after a 1,700 s server load). Another eval command runs unchanged.
GSM8K_PIN_RULE = "gsm8k-dataset-pin then HF_HUB_OFFLINE=1"


def pinned_dataset_args(words: list[str], revision: str) -> list[str]:
    """`words` (an evalscope eval command) with every dataset's EvalScope `dataset_revision` set to `revision`: in
    each entry of --dataset-args, else in a --dataset-args made for the --datasets names."""
    out = list(words)
    if "--dataset-args" in out:
        at = out.index("--dataset-args") + 1
        args = json.loads(out[at])
        out[at] = json.dumps({name: {**entry, "dataset_revision": revision} for name, entry in args.items()},
                             separators=(",", ":"))
        return out
    names: list[str] = []
    if "--datasets" in out:
        for word in out[out.index("--datasets") + 1:]:
            if word.startswith("--"):
                break
            names.append(word)
    if not names:
        raise ValueError("the eval command names no --datasets to pin a revision for")
    return out + ["--dataset-args", json.dumps({n: {"dataset_revision": revision} for n in names},
                                               separators=(",", ":"))]


def gsm8k_command(
    eval_config: Path, evalscope: Path, served_model: str, work_dir: Path, runner_temp: Path,
    dataset_revision: str = GSM8K_DATASET_REVISION, pin: Path | None = None, eval_batch_size: int | None = None,
) -> str:
    """TokenSpeed's eval command (eval.command of its CI eval config) pointed at the managed server, with
    EvalScope's dataset cache (--dataset-dir, gsm8k_dataset_dir) under RUNNER_TEMP, inside the job's run
    directory, instead of its default under ~/.cache/modelscope, and the dataset read at `dataset_revision`
    (pinned_dataset_args). With `pin` (the pin record's path) and a command gsm8k_pin_dataset names a Hugging Face
    dataset of, the dataset is first pinned in the client's Hugging Face cache and EvalScope runs offline
    (GSM8K_PIN_RULE)."""
    words = gsm8k_eval_words(eval_config, dataset_revision)
    if eval_batch_size is not None:  # GSM8K_BATCH_RULE: the client's concurrency in place of the eval config's
        words = gsm8k_batch_words(words, eval_batch_size)
    pinned = gsm8k_pin_dataset(words) if pin is not None else None
    out: list[str] = [f"RUNNER_TEMP={shlex.quote(str(runner_temp))}"]
    index = 0
    while index < len(words):
        word = words[index]
        if word.endswith("/bin/evalscope"):
            out.append(shlex.quote(str(evalscope)))
        elif word == "--api-url":
            out += [word, '"$SERVER_BASE_URL/v1"']
            index += 1
        elif word == "--model":
            out += [word, shlex.quote(served_model)]
            index += 1
        elif word.startswith("HF_HOME="):
            # An HF_HOME already in the job's environment (an --env-file holding a prepared dataset cache, with
            # HF_HUB_OFFLINE / HF_DATASETS_OFFLINE) is kept; otherwise the CI default under RUNNER_TEMP.
            default = word.partition("=")[2].replace("${RUNNER_TEMP:-/tmp}", "$RUNNER_TEMP")
            out.append(f'HF_HOME="${{HF_HOME:-{default}}}"')
        else:
            out.append(shlex.quote(word))
        index += 1
    if "--dataset-dir" not in words:
        out += ["--dataset-dir", shlex.quote(str(gsm8k_dataset_dir(runner_temp)))]
    if pinned is None:
        return " ".join(out + ["--work-dir", shlex.quote(str(work_dir))])
    # the environment words before the evalscope binary (RUNNER_TEMP, HF_HOME): the pin fills the client's own cache
    at = out.index(shlex.quote(str(evalscope)))
    q = shlex.quote
    step = [*out[:at], q(str(evalscope.parent / "python")), q(str(Path(__file__).resolve())), "gsm8k-dataset-pin",
            "--dataset", q(pinned), "--config", GSM8K_DATASET_CONFIG, "--revision", q(dataset_revision),
            "--output", q(str(pin))]
    return " ".join(step) + " && " + " ".join(
        [*out[:at], "HF_HUB_OFFLINE=1", *out[at:], "--work-dir", q(str(work_dir))])


# CLIENT_VENV_CHECK_RULE: `client-venv-check --venv V --lock L` is the emitted job's frozen() check run alone (its
# job template keeps its own copy, byte for byte): uv (python3's uv module when it has one, else the uv on PATH)
# `pip freeze --python V/bin/python`, sorted, against L sorted; equal or not, with the differing lines. A worker that
# checks a venv outside a job had to cut the line out of the template and eval it (dsv41-mi355-dep8-feature-ablation
# r1-data).
def client_venv_check(venv: Path, lock: Path) -> tuple[bool, list[str]]:
    """(freeze equals lock, the unified diff's lines, lock "-" and freeze "+", when not) (CLIENT_VENV_CHECK_RULE)"""
    import difflib
    uv = ["python3", "-m", "uv"]
    if subprocess.run([*uv, "--version"], capture_output=True).returncode != 0:
        uv = ["uv"]
    try:
        frozen = subprocess.run([*uv, "pip", "freeze", "--python", str(venv / "bin" / "python")], capture_output=True,
                                text=True, env={**os.environ, "NO_COLOR": "1"}).stdout
    except OSError:
        frozen = ""
    have, want = sorted(frozen.splitlines()), sorted(lock.read_text().splitlines())
    if have == want:
        return True, []
    return False, list(difflib.unified_diff(want, have, "lock", "freeze", lineterm="", n=0))


# EvalScope 1.11.1's gsm8k adapter (evalscope/benchmarks/gsm8k/gsm8k_adapter.py): subset_list ["main"], eval_split
# "test", train_split "train" (its default 4 few-shot examples); the splits gsm8k_dataset_pin fills.
GSM8K_DATASET_CONFIG = "main"
GSM8K_DATASET_SPLITS = ("test", "train")


def gsm8k_pin_dataset(words: list[str]) -> str | None:
    """The Hugging Face dataset an eval command reads, when GSM8K_PIN_RULE pins it: the command reads one dataset,
    gsm8k, from the Hugging Face hub (--dataset-hub huggingface) with a dataset_id in --dataset-args; else None."""
    hub = words[words.index("--dataset-hub") + 1] if "--dataset-hub" in words[:-1] else None
    if hub != "huggingface" or "--dataset-args" not in words[:-1]:
        return None
    args = json.loads(words[words.index("--dataset-args") + 1])
    if list(args) != ["gsm8k"] or not args["gsm8k"].get("dataset_id"):
        return None
    return args["gsm8k"]["dataset_id"]


# GSM8K_BATCH_RULE: `run --config --client-eval-batch-size NAME=N` gives the gsm8k client NAME EvalScope's
# --eval-batch-size N (the number of questions it keeps in flight) in place of the eval configuration's value (or
# after its words when the command names none); every other word, the dataset and the scoring are the configuration's.
def gsm8k_batch_words(words: list[str], eval_batch_size: int) -> list[str]:
    """The eval command's words with --eval-batch-size N (GSM8K_BATCH_RULE)."""
    if not isinstance(eval_batch_size, int) or eval_batch_size < 1:
        raise ValueError(f"eval_batch_size {eval_batch_size!r}: a positive integer")
    out = list(words)
    if "--eval-batch-size" in out[:-1]:
        out[out.index("--eval-batch-size") + 1] = str(eval_batch_size)
    else:
        out += ["--eval-batch-size", str(eval_batch_size)]
    return out


def gsm8k_eval_words(eval_config: Path, dataset_revision: str) -> list[str]:
    """The words of TokenSpeed's eval command (eval.command of its CI eval config) with the dataset revision pinned
    (pinned_dataset_args)."""
    import yaml  # TokenSpeed's eval configuration is YAML

    spec = yaml.safe_load(eval_config.read_text(encoding="utf-8"))
    return pinned_dataset_args(shlex.split(spec["eval"]["command"]), dataset_revision)


def gsm8k_dataset_dir(runner_temp: Path) -> Path:
    """EvalScope's dataset directory of the GSM8K clients (recorded with each gsm8k client)."""
    return runner_temp / "evalscope-datasets"


def config_recipe_env(args: argparse.Namespace, config: dict, config_path: Path) -> dict:
    """The configuration with its --recipe-env overrides (RECIPE_* names only) applied."""
    overrides = dict(item.partition("=")[::2] for item in getattr(args, "recipe_env", None) or [])
    bad = sorted(name for name in overrides if not re.fullmatch(r"RECIPE_[A-Z0-9_]+", name))
    if bad:
        raise ValueError(f"--recipe-env takes RECIPE_* names only, not {bad}")
    if overrides:
        config = {**config, "recipe_env": {**config["recipe_env"], **overrides}}
    return config


def config_server_env(args: argparse.Namespace, config: dict, config_path: Path, model_path: Path,
                      port: int) -> dict[str, str]:
    """The server environment a configuration's recipe resolves its argv under."""
    # --server-env beside --config gives only the host values the configuration asks for (host_server_env).
    host_env = dict(item.partition("=")[::2] for item in getattr(args, "server_env", None) or [])
    stray = sorted(set(host_env) - set(config["host_server_env"]))
    missing = sorted(set(config["host_server_env"]) - set(host_env))
    if stray or missing:
        raise ValueError(
            f"{config_path.name}: --server-env gives only host_server_env "
            f"{config['host_server_env']}: not named {stray}, missing {missing}"
        )
    return {
        **config["recipe_env"],
        **config["server_env"],
        "MODEL_PATH": str(model_path),
        "SERVER_HOST": "127.0.0.1",
        "SERVER_PORT": str(port),
        **{name: host_env[name] for name in config["host_server_env"]},
    }


def moved_dist_init(args: argparse.Namespace, recipe: Path, config_port: int, server_env: dict[str, str],
                    resolved: dict) -> dict:
    """The recipe record again when the effective server port moves an attention-DP recipe's DIST_INIT_ADDR
    (server_env gains it; derived_dist_init_addr); else `resolved` unchanged."""
    dist_init_addr = derived_dist_init_addr(args.server_port, config_port, server_env, resolved)
    if dist_init_addr is None:
        return resolved
    server_env["DIST_INIT_ADDR"] = dist_init_addr
    resolved = recipe_print_argv(recipe, server_env, getattr(args, "run_dir", None))
    words = resolved.get("argv") or []
    if words[words.index("--dist-init-addr") + 1] != dist_init_addr:
        raise ValueError(
            f"recipe {recipe.name} ignores DIST_INIT_ADDR={dist_init_addr} (server port "
            f"{args.server_port or config_port})"
        )
    return resolved


def config_print_argv(args: argparse.Namespace) -> dict:
    """run --config C --print-argv: the recipe record a run or an emitted job of C would record as recipe_argv
    (the recipe's own --print-argv JSON), with nothing started, written or checked out."""
    config_path = args.config.resolve()
    config = config_recipe_env(args, load_serving_config(config_path), config_path)
    port = args.server_port or config["server"]["port"]
    recipe = recipe_path(config, getattr(args, "recipe_root", None))
    server_env = config_server_env(args, config, config_path, Path(os.path.abspath(args.model_path)), port)
    resolved = recipe_print_argv(recipe, server_env, getattr(args, "run_dir", None))
    return moved_dist_init(args, recipe, config["server"]["port"], server_env, resolved)


def config_run_argv(args: argparse.Namespace) -> tuple[list[str], dict]:
    """Expand --config into manage_server.py run options (all but --gpu-ids/--execute)."""
    config_path = args.config.resolve()
    config = config_recipe_env(args, load_serving_config(config_path), config_path)
    # the --recipe-env overrides (recorded as recipe_env_overrides; --otlp-sink adds its endpoint below)
    overrides = dict(item.partition("=")[::2] for item in getattr(args, "recipe_env", None) or [])
    # A RECIPE_* variable set by an --env-file reaches the server but not the recipe's --print-argv
    # record, so the record would not say what ran: such a variant goes through --recipe-env.
    for env_file in [path for path in getattr(args, "env_file", None) or [] if Path(path).is_file()]:
        assigned = re.findall(
            r"^\s*(?:export\s+)?(RECIPE_[A-Za-z0-9_]*)=", Path(env_file).read_text(encoding="utf-8"), re.M
        )
        if assigned:
            raise ValueError(
                f"--env-file {env_file} sets {sorted(set(assigned))}: give a recipe variant with --recipe-env "
                "(or a configuration), so the recorded recipe_argv is the one the server runs"
            )
    config, added_clients = add_config_clients(config, getattr(args, "add_client", None) or [])
    configured = [client["name"] for client in config["clients"]]
    durations = {}
    for item in getattr(args, "client_duration", None) or []:
        name, _, seconds = item.partition("=")
        kind = next((c["kind"] for c in config["clients"] if c["name"] == name), None)
        if kind != "infx-agentic":
            raise ValueError(f"--client-duration {item}: {name!r} is not an infx-agentic client of {config_path.name}")
        if not re.fullmatch(r"[1-9][0-9]*", seconds):
            raise ValueError(f"--client-duration {item}: SECONDS is a positive integer")
        durations[name] = int(seconds)
    if durations:
        config = {
            **config,
            "clients": [{**c, "duration": durations[c["name"]]} if c["name"] in durations else c
                        for c in config["clients"]],
        }
    batches = {}  # GSM8K_BATCH_RULE: --client-eval-batch-size NAME=N
    for item in getattr(args, "client_eval_batch_size", None) or []:
        name, _, n = item.partition("=")
        kind = next((c["kind"] for c in config["clients"] if c["name"] == name), None)
        if kind != "gsm8k":
            raise ValueError(f"--client-eval-batch-size {item}: {name!r} is not a gsm8k client of {config_path.name}")
        if not re.fullmatch(r"[1-9][0-9]*", n):
            raise ValueError(f"--client-eval-batch-size {item}: N is a positive integer")
        batches[name] = int(n)
    if batches:
        config = {
            **config,
            "clients": [{**c, "eval_batch_size": batches[c["name"]]} if c["name"] in batches else c
                        for c in config["clients"]],
        }
    unknown = [name for name in args.client if name not in configured]
    if unknown:
        raise ValueError(f"--client {unknown} not in {config_path.name} (clients: {configured})")
    selected = [name for name in configured if not args.client or name in args.client]
    fast: dict[str, str] = {}  # configured name -> the measured name of its fast-warmup run
    for name in getattr(args, "client_fast_warmup", None) or []:
        kind = next((c["kind"] for c in config["clients"] if c["name"] == name), None)
        if kind != "infx-agentic":
            raise ValueError(f"--client-fast-warmup {name}: not an infx-agentic client of {config_path.name}")
        if name in durations:
            raise ValueError(
                f"--client-fast-warmup {name} with --client-duration {name}={durations[name]}: InferenceX's fast mode "
                f"sets the profile itself ({INFX_FAST_WARMUP['profile_s']} s)"
            )
        if name not in selected:
            raise ValueError(f"--client-fast-warmup {name}: not a selected client ({selected})")
        if name + FAST_WARMUP_SUFFIX in configured:
            raise ValueError(f"--client-fast-warmup {name}: {config_path.name} already has a client "
                             f"{name + FAST_WARMUP_SUFFIX}")
        fast[name] = name + FAST_WARMUP_SUFFIX
    if fast:
        # The fast-warmup run is its own measured client: InferenceX's DURATION is the profile it runs, and the
        # name (aggregate, measurement record, point verdict) is never the full point's.
        config = {
            **config,
            "clients": [
                {
                    **c,
                    "name": fast[c["name"]],
                    "duration": INFX_FAST_WARMUP["profile_s"],
                    "env": {**c.get("env", {}), INFX_FAST_WARMUP["variable"]: INFX_FAST_WARMUP["value"]},
                }
                if c["name"] in fast
                else c
                for c in config["clients"]
            ],
        }
        selected = [fast.get(name, name) for name in selected]
    warm: dict[str, dict] = {}  # configured name -> its warmup-requests run (WARMUP_REQUESTS)
    for item in getattr(args, "client_warmup_requests", None) or []:
        name, _, count = item.partition("=")
        if name in fast:
            raise ValueError(
                f"--client-warmup-requests {item} with --client-fast-warmup {name}: InferenceX's fast mode passes its "
                f"own {WARMUP_REQUESTS['option']} {INFX_FAST_WARMUP['warmup_requests_per_lane']} (agentx refuses the "
                "option twice)"
            )
        kind = next((c["kind"] for c in config["clients"] if c["name"] == name), None)
        if kind != "infx-agentic":
            raise ValueError(f"--client-warmup-requests {item}: {name!r} is not an infx-agentic client of {config_path.name}")
        if not re.fullmatch(r"[1-9][0-9]*", count) or not WARMUP_REQUESTS["min"] <= int(count) <= WARMUP_REQUESTS["max"]:
            raise ValueError(
                f"--client-warmup-requests {item}: N is an integer in {WARMUP_REQUESTS['min']}-{WARMUP_REQUESTS['max']} "
                f"(the agentx preset's own is {WARMUP_REQUESTS['preset_requests_per_lane']}: leave the option out)"
            )
        if name in warm:
            raise ValueError(f"--client-warmup-requests {item}: {name} is given twice")
        if name not in selected:
            raise ValueError(f"--client-warmup-requests {item}: {name} is not a selected client ({selected})")
        measure = name + WARMUP_REQUESTS["suffix"] % int(count)
        if measure in configured:
            raise ValueError(f"--client-warmup-requests {item}: {config_path.name} already has a client {measure}")
        client = next(c for c in config["clients"] if c["name"] == name)
        words = client.get("env", {}).get(WARMUP_REQUESTS["variable"], "").split() or [WARMUP_REQUESTS["placeholder"]]
        value = " ".join([*words, WARMUP_REQUESTS["option"], count])
        warm[name] = {
            "measure": measure,
            "warmup_requests_per_lane": int(count),
            "label": WARMUP_REQUESTS["label"] % int(count),
            "variable": WARMUP_REQUESTS["variable"],
            "value": value,
            "preset_requests_per_lane": WARMUP_REQUESTS["preset_requests_per_lane"],
            "source": WARMUP_REQUESTS["source"],
        }
    if warm:
        # The warmup-requests run is its own measured client, as a fast-warmup run is: its aggregate, measurement
        # record and point verdict never carry the name of a full InferenceX point.
        config = {
            **config,
            "clients": [
                {
                    **c,
                    "name": warm[c["name"]]["measure"],
                    "env": {
                        **c.get("env", {}),
                        WARMUP_REQUESTS["variable"]: warm[c["name"]]["value"],
                        INFX_FAST_WARMUP["variable"]: "0",
                    },
                }
                if c["name"] in warm
                else c
                for c in config["clients"]
            ],
        }
        selected = [warm[name]["measure"] if name in warm else name for name in selected]
    cut: dict[str, dict] = {}  # configured name -> its --client-max-seconds (CLIENT_MAX_SECONDS_RULE)
    for item in getattr(args, "client_max_seconds", None) or []:
        name, _, seconds = item.partition("=")
        kind = next((c["kind"] for c in load_serving_config(config_path)["clients"] if c["name"] == name), None)
        if kind not in ("matrix", "gsm8k", "infx-agentic", "aiperf-dataset"):
            raise ValueError(f"--client-max-seconds {item}: {name!r} is not a measured client of {config_path.name}")
        measure = warm[name]["measure"] if name in warm else fast.get(name, name)
        if measure not in selected:
            raise ValueError(f"--client-max-seconds {item}: {name} is not a selected client ({selected})")
        cut[name] = {"measure": measure, "seconds": float(seconds)}
    cut_by_measure = {spec["measure"]: spec["seconds"] for spec in cut.values()}
    kinds = {client["kind"] for client in config["clients"] if client["name"] in selected}
    need_venv = bool(kinds & VENV_CLIENT_KINDS)
    for name in (
        "model_path",
        "tokenspeed_source",
        *(["client_venv"] if need_venv else []),
        *(["inferencex"] if kinds & {"infx-agentic", "aiperf-dataset"} else []),
        "run_dir",
    ):
        if getattr(args, name, None) is None:
            raise ValueError(f"--config needs --{name.replace('_', '-')}")
    matrix_options = {
        client["name"]: matrix_client_options(config, client)
        for client in config["clients"]
        if client["kind"] == "matrix" and client["name"] in selected
    }
    # Only a selected token-corpus matrix client needs the bank; random-token prompts need none.
    need_bank = any(o["prompt_source"] == "token-corpus" for o in matrix_options.values())
    if need_bank and args.token_corpus is None:
        raise ValueError(
            "--config needs --token-corpus (a selected matrix client uses token-corpus prompts)"
        )
    server = config["server"]
    port = args.server_port or server["port"]
    recipe = recipe_path(config, getattr(args, "recipe_root", None))
    sink_listen = None
    if getattr(args, "otlp_sink", None):
        # OTLP_SINK_RULE: the job's receiver in its port block, its endpoint the recipe's trace knob
        sink_listen = f"127.0.0.1:{port + OTLP_SINK_PORT_OFFSET}" if args.otlp_sink == "auto" else args.otlp_sink
        if "RECIPE_OTLP_TRACES_ENDPOINT" in config["recipe_env"]:
            raise ValueError("--otlp-sink sets RECIPE_OTLP_TRACES_ENDPOINT itself: the configuration or --recipe-env "
                             f"sets it ({config['recipe_env']['RECIPE_OTLP_TRACES_ENDPOINT']})")
        overrides["RECIPE_OTLP_TRACES_ENDPOINT"] = f"http://{sink_listen}/v1/traces"
        config = {**config, "recipe_env": {**config["recipe_env"], **overrides}}
    run_dir = args.run_dir.resolve()
    absolute = lambda path: Path(os.path.abspath(path))  # noqa: E731 - keep the given names
    model_path, source = absolute(args.model_path), absolute(args.tokenspeed_source)
    # Without a selected EvalScope client the venv is not used (its path, when given, is still recorded).
    venv = absolute(args.client_venv) if args.client_venv is not None else Path("/nonexistent-client-venv")
    bank = absolute(args.token_corpus) if args.token_corpus is not None else None
    python, evalscope = venv / "bin/python", venv / "bin/evalscope"
    server_env = config_server_env(args, config, config_path, model_path, port)
    # the record the run's own --record recipe_argv gives: SERVER_RUN_DIR as run sets it (SERVER_RUN_DIR_RULE)
    resolved = recipe_print_argv(recipe, server_env, run_dir)
    env_file_refusal(recipe, server_env,
                     [Path(path) for path in getattr(args, "env_file", None) or [] if Path(path).is_file()])
    if sink_listen is not None and (resolved.get("variant") or {}).get("otlp_traces_endpoint") != \
            overrides["RECIPE_OTLP_TRACES_ENDPOINT"]:
        raise ValueError(f"--otlp-sink: recipe {recipe} does not name RECIPE_OTLP_TRACES_ENDPOINT in its record (no "
                         "trace knob: the toolkit's TokenSpeed recipes have it, --recipe-root <toolkit>/serving/recipes)")
    engine = resolved.get("engine") or "tokenspeed"
    for client in config["clients"]:
        framework = client.get("framework", "tokenspeed")
        if client["kind"] == "infx-agentic" and client["name"] in selected and framework != engine:
            raise ValueError(
                f"{config_path.name}: {client['name']}: framework {framework} is not the recipe's engine {engine}"
            )
    resolved = moved_dist_init(args, recipe, server["port"], server_env, resolved)

    def pick(name, default):
        value = getattr(args, name, None)
        return str(value if value is not None else default)

    argv = [
        "--command-file",
        str(recipe),
        "--state-file",
        str(run_dir / "server.json"),
        "--stdout-log",
        str(run_dir / "server.stdout.log"),
        "--stderr-log",
        str(run_dir / "server.stderr.log"),
        "--health-url",
        f"http://127.0.0.1:{port}{server['health_path']}",
        "--timeout-seconds",
        pick("timeout_seconds", server["timeout_seconds"]),
        "--poll-seconds",
        pick("poll_seconds", server["poll_seconds"]),
        "--gpu-topology-root",
        pick("gpu_topology_root", server["topology_root"]),
        "--gpu-process-root",
        pick("gpu_process_root", server["process_root"]),
        "--proc-root",
        pick("proc_root", server["proc_root"]),
        "--gpu-count",
        pick("gpu_count", server["gpu_count_host"]),
        "--gpu-poll-seconds",
        pick("gpu_poll_seconds", server["gpu_poll_seconds"]),
        "--gpu-timeout-seconds",
        pick("gpu_timeout_seconds", server["gpu_timeout_seconds"]),
        "--run-dir",
        str(run_dir),
        "--stop-grace-seconds",
        str(server["stop_grace_seconds"]),
        "--measurement-record",
        str(args.measurement_record),
        "--window-interval",
        str(server["window_interval"]),
        "--measure-repo",
        f"amd-tracking={REPOSITORY_ROOT}",
        "--measure-repo",
        f"tokenspeed={source}",
        "--measure-tool",
        str(config_path),
        "--measure-tool",
        str(recipe),
        "--measure-tool",
        str(MATRIX_PATH),
        "--measure-note",
        f"serving configuration {config_path.name}",
        "--record",
        f"recipe_argv=bash {shlex.quote(str(recipe))} --print-argv",
        "--record",
        f"tokenspeed_head=git -C {shlex.quote(str(source))} rev-parse HEAD",
    ]
    if SERVING_TOOLS_ROOT is not None:
        # The toolkit port and the recipes beside it are measured tools: their checkout's head and changes.
        argv += ["--measure-repo", f"serving-tools={SERVING_TOOLS_ROOT}"]
    for sibling in sorted(recipe.parent.glob("*-common.sh")):
        # A reference-engine recipe never sources TokenSpeed's common script (the toolkit's TokenSpeed port beside
        # its own in recipes/<model>/): not one of its tools, so its jobs measure what they measured before the port.
        if engine != "tokenspeed" and sibling.name.startswith("tokenspeed-"):
            continue
        argv += ["--measure-tool", str(sibling)]
    recipe_text = recipe.read_text(encoding="utf-8")
    for shared in sorted(recipe.parent.parent.glob("*-common.sh")):  # recipes/<shared>-common.sh
        if f"/../{shared.name}" in recipe_text:
            argv += ["--measure-tool", str(shared)]
    for hook_dir in resolved.get("engine_pythonpath") or ():
        # an opt-in engine hook a recipe puts first on the engine's PYTHONPATH (vLLM's RECIPE_STEP_RECORD
        # sitecustomize.py): one of the server's tools, so the emitted job checks it too
        for hook in sorted(Path(hook_dir).glob("*.py")):
            argv += ["--measure-tool", str(hook)]
    if any(o["workload"] == "model" for o in matrix_options.values()):
        argv += ["--measure-tool", str(model_config_path(config["model"]))]
    # Every configuration run opens a load window at the spawn and records the server's KV capacity.
    attention_dp = int((resolved.get("variant") or {}).get("data_parallel_size") or 1)
    argv += ["--load-window", "--attention-dp", str(attention_dp)]
    kv_table_path, layout = kv_table_and_layout(config["model"], config["recipe"], config["recipe_env"])
    if kv_table_path is not None:
        argv += ["--kv-table", str(kv_table_path)]
        if layout is not None:
            argv += ["--kv-layout", layout]
    if engine != "tokenspeed":  # KV_REFERENCE_RULE: a reference engine's start without an expected pool
        argv += ["--kv-engine", engine]
    argv += ["--start-method", getattr(args, "start_method", None) or "auto"]
    argv += ["--tokenspeed-source", str(source)]
    if sink_listen is not None:
        argv += ["--otlp-sink", sink_listen, "--measure-tool", str(OTLP_SINK_PATH)]
    if getattr(args, "server_profile", None):
        profile_dir = absolute(args.server_profile_dir) if args.server_profile_dir else run_dir / SERVER_PROFILE_DIR
        argv += ["--server-profile", args.server_profile, "--server-profile-dir", str(profile_dir),
                 "--measure-tool", str(SERVER_PROFILE_PATH)]
        if getattr(args, "server_profile_phase", "client") != "client":
            argv += ["--server-profile-phase", args.server_profile_phase]
    if getattr(args, "tokenspeed_commit", None):
        argv += ["--tokenspeed-commit", args.tokenspeed_commit]
    if getattr(args, "require_tokenspeed_commit", None):
        argv += ["--require-tokenspeed-commit", args.require_tokenspeed_commit]
    if getattr(args, "require_clean_tokenspeed", False):
        argv.append("--require-clean-tokenspeed")
    min_capacity = (
        args.min_token_capacity
        if args.min_token_capacity is not None
        else server["min_token_capacity"]
    )
    if min_capacity is not None:
        argv += ["--min-token-capacity", str(int(min_capacity))]
    for name in selected if args.client else []:
        argv += ["--client", name]
    if server["ignore_owner_max_vram_bytes"] is not None:
        argv += ["--ignore-owner-max-vram-bytes", str(server["ignore_owner_max_vram_bytes"])]
    if server["keep_going"]:
        argv.append("--keep-going")
    stall_seconds = args.stall_seconds if getattr(args, "stall_seconds", None) is not None else server["stall_seconds"]
    if stall_seconds is not None:
        argv += ["--stall-seconds", str(stall_seconds)]
    if server["gpu_processes_command"]:
        argv += ["--gpu-processes-command", server["gpu_processes_command"]]
    if args.drm_root is not None:
        argv += ["--drm-root", str(args.drm_root)]
    attribution = pick("gpu_attribution", server["gpu_attribution"])
    argv += ["--gpu-attribution", attribution]
    # HOST_MEMORY_RULE settings a configuration (server.host_memory_*) or this command line gives; none by default
    for field, (flag, default) in HOST_MEMORY_OPTIONS.items():
        given = getattr(args, field, default)
        value = given if given != default else server[field]
        if value is not None and value != default:
            argv += [flag, str(value)]
    for name, value in server_env.items():
        argv += ["--server-env", f"{name}={value}"]
    served = config["served_model_name"]
    gsm8k_temp = run_dir / "gsm8k-cache"  # RUNNER_TEMP of the GSM8K clients (their dataset cache)
    clients = []
    for client in config["clients"]:
        name, kind = client["name"], client["kind"]
        if name not in selected:
            continue
        out = run_dir / name
        if kind == "smoke":
            body = json.dumps(
                {
                    "model": served,
                    "prompt": client.get("prompt", "The capital of France is"),
                    "max_tokens": client.get("max_tokens", 16),
                    "temperature": 0,
                }
            )
            command = (
                f"mkdir -p {shlex.quote(str(out))} && curl -sS -f -m {int(client.get('timeout_seconds', SMOKE_TIMEOUT_SECONDS))} "
                '"$SERVER_BASE_URL/v1/completions" '
                f"-H 'Content-Type: application/json' -d {shlex.quote(body)} -o {shlex.quote(str(out / 'smoke.json'))}"
                f" && cat {shlex.quote(str(out / 'smoke.json'))}"
            )
            argv += ["--client-command", command]
        elif kind == "vram":
            # VRAM use per GPU and the GPU processes at readiness (information, not a measurement).
            q = shlex.quote
            command = (
                f"mkdir -p {q(str(out))}; "
                f"rocm-smi --showmemuse --showmeminfo vram > {q(str(out / 'rocm-smi.txt'))} 2>&1; "
                f"rocm-smi --showmeminfo vram --json > {q(str(out / 'rocm-smi.json'))} 2>&1; "
                f"amd-smi process > {q(str(out / 'amd-smi-process.txt'))} 2>&1; "
                f"cat {q(str(out / 'rocm-smi.txt'))} || true"
            )
            argv += ["--client-command", command]
        elif kind == "snapshot":
            command = (
                f"mkdir -p {shlex.quote(str(out))}; "
                f"{shlex.quote(sys.executable)} {shlex.quote(str(GPU_ADMISSION_PATH))} window run "
                f'--gpus "$MANAGE_SERVER_GPUS" --own-pgid "$MANAGE_SERVER_PGID" '
                f"--interval {server['window_interval']} --seconds {client.get('seconds', 2)} "
                f"--gpu-count {pick('gpu_count', server['gpu_count_host'])} "
                f"--topology-root {shlex.quote(pick('gpu_topology_root', server['topology_root']))} "
                f"--process-root {shlex.quote(pick('gpu_process_root', server['process_root']))} "
                f"--proc-root {shlex.quote(pick('proc_root', server['proc_root']))} "
                + (f"--drm-root {shlex.quote(str(args.drm_root))} " if args.drm_root else "")
                + f"--attribution {attribution} "
                + f'--out {shlex.quote(str(out))} || echo "snapshot {name}: window rc=$? (information only)"'
            )
            argv += ["--client-command", command]
        elif kind == "matrix":
            options = matrix_options[name]
            flags = options["flags"]
            fixed = [
                str(python),
                str(MATRIX_PATH),
                "--evalscope-bin",
                str(evalscope),
                "--model-name",
                served,
                "--tokenizer-path",
                str(model_path),
                "--server-command-file",
                str(recipe),
                "--output-root",
                str(out),
            ]
            if options["prompt_source"] == "token-corpus":
                fixed += ["--token-corpus", str(bank)]
            command = (
                " ".join(shlex.quote(word) for word in fixed)
                + ' --url "$SERVER_BASE_URL/v1/completions" '
                + " ".join(shlex.quote(word) for word in _matrix_argv(flags))
                + " --execute"
            )
            argv += [
                "--measure",
                f"{name}={command}",
                "--measure-result",
                f"{name}={out}/**/*.json",
            ]
        elif kind == "infx-agentic":
            inferencex = absolute(args.inferencex)
            client_python = absolute(args.agentic_python) if args.agentic_python is not None else None
            if client_python is not None and agentic_python_problem(client_python):
                raise ValueError(agentic_python_problem(client_python))
            command, agentic_env = infx_agentic_command(
                client,
                out=out,
                inferencex=inferencex,
                served=served,
                model_path=model_path,
                gpu_count=config["gpu_count"],
                metrics_url=recipe_metrics_url(resolved),
                client_python=client_python,
            )
            argv += [
                "--measure",
                f"{name}={command}",
                "--measure-result",
                f"{name}={out}/{name}.json",
                "--measure-result",
                f"{name}={out}/{name}.acceptance.json",
            ]
            if name in fast.values():
                argv += ["--fast-warmup-measure", name]
            for spec in warm.values():
                if spec["measure"] == name:
                    argv += ["--warmup-requests-measure", f"{name}={spec['warmup_requests_per_lane']}"]
            record = f"inferencex_head=git -C {shlex.quote(str(inferencex))} rev-parse HEAD"
            if record not in argv:
                # InferenceX is a measured repository: its commit and clean state go into each record.
                argv += ["--record", record, "--measure-repo", f"inferencex={inferencex}"]
        elif kind == "aiperf-dataset":
            # AIPERF_DATASET_RULE: AIPerf on the client's dataset file, infx-agentic's result and acceptance plumbing
            inferencex = absolute(args.inferencex)
            client_python = absolute(args.agentic_python) if args.agentic_python is not None else None
            command, agentic_env, dataset_record = aiperf_dataset_command(
                client, out=out, inferencex=inferencex, served=served, model_path=model_path,
                metrics_url=recipe_metrics_url(resolved), client_python=client_python)
            argv += [
                "--measure",
                f"{name}={command}",
                "--measure-result",
                f"{name}={out}/result/aiperf_artifacts/profile_export_aiperf.json",
                "--measure-result",
                f"{name}={out}/{name}.dataset.json",
                "--measure-result",
                f"{name}={out}/{name}.acceptance.json",
            ]
            record = f"inferencex_head=git -C {shlex.quote(str(inferencex))} rev-parse HEAD"
            if record not in argv:
                argv += ["--record", record, "--measure-repo", f"inferencex={inferencex}"]
        else:
            eval_config = source / client["eval_config"]
            if not eval_config.is_file():
                # A refusal naming the client, as the other --config refusals do, not open()'s traceback.
                raise ValueError(
                    f"client {name}: eval_config {client['eval_config']} is not a file under --tokenspeed-source {source}"
                )
            revision = client.get("dataset_revision", GSM8K_DATASET_REVISION)
            command = f"mkdir -p {shlex.quote(str(out))} && " + gsm8k_command(
                eval_config, evalscope, served, out, gsm8k_temp, revision, pin=out / f"{name}.dataset.json",
                eval_batch_size=client.get("eval_batch_size"),
            )
            pinned = gsm8k_pin_dataset(gsm8k_eval_words(eval_config, revision))
            argv += [
                "--measure",
                f"{name}={command}",
                "--measure-result",
                f"{name}={out}/**/reports/**/*.json",
                "--measure-tool",
                str(eval_config),
            ]
        if name in cut_by_measure:
            argv += ["--client-max-seconds", f"{name}={cut_by_measure[name]:g}"]
        entry = {"name": name, "kind": kind, "measured": kind in ("matrix", "gsm8k", "infx-agentic", "aiperf-dataset")}
        if kind == "infx-agentic":
            entry.update(inferencex=str(absolute(args.inferencex)), env=agentic_env,
                         dataset_revision=client.get("dataset_revision"))
            if client.get("agentx_args"):
                entry["agentx_args"] = list(client["agentx_args"])  # AGENTX_ARGS_RULE
        if kind == "aiperf-dataset":
            entry.update(inferencex=str(absolute(args.inferencex)), env=agentic_env, dataset=dataset_record)
        if kind == "gsm8k":
            entry["dataset_dir"] = str(gsm8k_dataset_dir(gsm8k_temp))
            entry["dataset_revision"] = client.get("dataset_revision", GSM8K_DATASET_REVISION)
            # GSM8K_PIN_RULE: the pin record the client step writes before its offline EvalScope run, else null
            entry["dataset_pin"] = str(out / f"{name}.dataset.json") if pinned else None
            if client.get("eval_batch_size") is not None:  # GSM8K_BATCH_RULE
                entry["eval_batch_size"] = client["eval_batch_size"]
        if kind == "matrix":
            # What the matrix runs, beside the job: its options and where its prompts come from.
            entry.update(
                prompt_source=options["prompt_source"],
                workload=options["workload"],
                workload_overrides=options["overrides"],
                matrix_argv=_matrix_argv(flags),
            )
        clients.append(entry)
    # The caller's own --measure-tool / --measure-result (e.g. a --measure step's client, step_proxy.py and the
    # batch_log.py it imports) go into the run beside the configuration's, so its measurement records hash them and
    # an emitted job checks them before it starts; a tool the configuration already measures is not repeated.
    measured_tools = {argv[i + 1] for i, word in enumerate(argv[:-1]) if word == "--measure-tool"}
    caller_tools = []
    for tool in getattr(args, "measure_tool", None) or []:
        path = str(absolute(tool))
        if path not in measured_tools:
            measured_tools.add(path)
            caller_tools.append(path)
            argv += ["--measure-tool", path]
    caller_results = []
    for item in getattr(args, "measure_result", None) or []:
        result_name, _, pattern = item.partition("=")
        caller_results.append(f"{result_name}={absolute(pattern)}")
        argv += ["--measure-result", caller_results[-1]]
    meta = {
        "config": str(config_path),
        "config_sha256": sha256_file(config_path),
        "recipe": str(recipe),
        "recipe_sha256": sha256_file(recipe),
        "recipe_argv": resolved,
        "server_env": server_env,
        "recipe_env_overrides": overrides,
        "clients": clients,
        "gpu_count": config["gpu_count"],
        "client_python": str(python),
        "token_corpus": str(bank) if bank is not None else None,
        "need_token_corpus": need_bank,
        "need_client_venv": need_venv,
        "token_corpus_spec": config.get("token_corpus", {}),
        "tokenspeed_source": str(source),
        "model_path": str(model_path),
        "selected_clients": selected if args.client else None,
        "engine": engine,
        "attention_dp": attention_dp,
        "min_token_capacity": min_capacity,
        "server_port": port,
    }
    if caller_tools or caller_results:
        meta["caller_measure"] = {"tools": caller_tools, "results": caller_results}
    if durations:
        meta["client_duration_overrides"] = durations
    if batches:
        meta["client_eval_batch_size_overrides"] = batches
    if added_clients:
        meta["added_clients"] = {"files": added_clients, "rule": ADD_CLIENT_RULE}
    if fast:
        meta["client_fast_warmup"] = {
            name: {**INFX_FAST_WARMUP, "measure": measure} for name, measure in fast.items()
        }
    if warm:
        meta["client_warmup_requests"] = warm
    if cut:
        meta["client_max_seconds"] = {name: {**spec, "rule": CLIENT_MAX_SECONDS_RULE} for name, spec in cut.items()}
    if getattr(args, "server_profile", None):
        meta["server_profile"] = {"activities": args.server_profile, "dir": argv[argv.index("--server-profile-dir") + 1],
                                  "rule": SERVER_PROFILE_RULE}
    if sink_listen is not None:
        meta["otlp_sink"] = {"listen": sink_listen, "endpoint": overrides["RECIPE_OTLP_TRACES_ENDPOINT"],
                             "spans": str(run_dir / OTLP_SINK_FILES["spans"]), "rule": OTLP_SINK_RULE}
    return argv, meta


JOB = r"""#!/usr/bin/env bash
# Generated by manage_server.py run --config --emit-job; do not edit, regenerate.
# config: @CONFIG@ sha256 @CONFIG_SHA256@
# recipe: @RECIPE@ sha256 @RECIPE_SHA256@ variant @VARIANT@
# clients: @CLIENTS@
# deadline: @DEADLINE_NOTE@
# evalscope lock: @LOCK_NOTE@
# Run under gpu-queue (it sets HIP_VISIBLE_DEVICES / GPU_QUEUE_HIP to the claimed GPUs).
# Precedence: SERVING_DEADLINE_UTC=<ISO 8601> in the environment of the job (or an --env-file) overrides the
# emitted deadline; either stops clients and server at that time.
set -uo pipefail
for env_file in @ENV_FILES@; do set -a; . "$env_file"; set +a; done
OUT=@RUN_DIR@
mkdir -p "$OUT"
# PyTorch's kernel cache (PYTORCH_KERNEL_CACHE_PATH, else XDG_CACHE_HOME/torch/kernels, else ~/.cache/torch/kernels)
# exists before the server's ranks start: they otherwise make it concurrently, PyTorch's recursive mkdir can count a
# directory another rank made first as a failure, and a rank that fails logs "Specified kernel cache directory could
# not be created" and runs without the cache (scope-eval and r18-rect of run 20261230T144710Z-f9355b889c).
mkdir -p "${PYTORCH_KERNEL_CACHE_PATH:-${XDG_CACHE_HOME:-${HOME:-}/.cache}/torch/kernels}" 2>/dev/null || true
GPUS="${GPU_QUEUE_HIP:-${HIP_VISIBLE_DEVICES:?run under gpu-queue, which sets HIP_VISIBLE_DEVICES}}"
read -r -a GPU_LIST <<<"${GPUS//,/ }"
[ "${#GPU_LIST[@]}" -eq @GPU_COUNT@ ] || { echo "job: needs @GPU_COUNT@ GPUs, got $GPUS" >&2; exit 2; }
log() { printf '%s job: %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$OUT/job-events.log" >&2; }
@TOOL_CHECK@
@TS_BIN_CHECK@
@ZMQ_SOCKET_DIR@@AMD_TRACKING_EXPORT@# Client prerequisites: EvalScope venv equal to the lock; the real-token corpus of token-corpus
# matrix clients (built when missing; random-token clients need none).
VENV=@VENV@ LOCK=@LOCK@ BANK=@BANK@
if [ -n "$LOCK" ] && ((@NEED_VENV@)); then
  # uv: the uv module of python3 when it has one, else the uv executable on PATH (a host whose python3 has no
  # uv module, and whose `python3 -m venv` lacks ensurepip: `uv venv --seed` seeds pip itself). The cache of uv
  # follows UV_CACHE_DIR (or XDG_CACHE_HOME) in the environment of the job, e.g. from an --env-file.
  if python3 -m uv --version >/dev/null 2>&1; then uv_() { python3 -m uv "$@"; }; UV_NOTE="python3 -m uv"
  else uv_() { uv "$@"; }; UV_NOTE="$(command -v uv || echo 'uv (not on PATH)')"; fi
  frozen() { diff <(NO_COLOR=1 uv_ pip freeze --python "$VENV/bin/python" 2>/dev/null | sort) <(sort "$LOCK") >/dev/null; }
  if ! frozen; then
    log "client venv differs from the lock: building $VENV with $UV_NOTE (cache ${UV_CACHE_DIR:-uv default})"
    uv_ venv --seed --clear "$VENV" && NO_COLOR=1 uv_ pip install --python "$VENV/bin/python" -r "$LOCK" \
      || { log "venv build failed"; exit 4; }
    frozen || { log "venv freeze differs from the lock after the build"; exit 4; }
  fi
  log "client venv freeze equals the lock"
fi
if ((@NEED_VENV@)); then
  [ -x "$VENV/bin/python" ] && [ -x "$VENV/bin/evalscope" ] || { log "no client venv at $VENV"; exit 4; }
else log "no EvalScope client selected: client venv not needed"; fi
if ((@NEED_BANK@)) && [ ! -f "$BANK/tokens.u32le" ]; then
  log "building the token corpus $BANK"
  "$VENV/bin/python" @CORPUS@ --source @TS_SRC@ --format git-docs --git-revision @TS_REV@ --model @MODEL_PATH@     --trust-remote-code no --token-count @TOKEN_COUNT@ --output "$BANK" || { log "token corpus build failed"; exit 4; }
fi
if ((@NEED_BANK@)); then log "token corpus $BANK/tokens.u32le sha256 $(sha256sum "$BANK/tokens.u32le" | cut -d' ' -f1)"
else log "no token-corpus matrix client selected: token corpus not needed"; fi
EMITTED_DEADLINE_UTC=@DEADLINE@
DEADLINE_UTC="${SERVING_DEADLINE_UTC:-$EMITTED_DEADLINE_UTC}"
if [ -n "${SERVING_DEADLINE_UTC:-}" ]; then log "deadline $DEADLINE_UTC (SERVING_DEADLINE_UTC; emitted: ${EMITTED_DEADLINE_UTC:-none})"
elif [ -n "$DEADLINE_UTC" ]; then log "deadline $DEADLINE_UTC (emitted with --deadline-utc)"
else log "no deadline"; fi
log "run on GPUs $GPUS"
exec python3 @MANAGE_SERVER@ run @RUN_ARGV@ --gpu-ids "${GPU_LIST[@]}" ${DEADLINE_UTC:+--deadline-utc "$DEADLINE_UTC"} --execute
"""


def emit_job(args: argparse.Namespace) -> dict:
    _deadline_seconds(args.deadline_utc)  # refuse a malformed deadline before anything is written
    argv, meta = config_run_argv(args)
    meta["deadline_utc"] = args.deadline_utc
    q = shlex.quote
    lock = args.evalscope_lock.resolve() if args.evalscope_lock else None
    if lock is not None and not lock.is_file():
        raise ValueError(f"--evalscope-lock {lock} is not a file")
    lock_sha256 = sha256_file(lock) if lock else None
    meta["evalscope_lock"] = str(lock) if lock else None
    meta["evalscope_lock_sha256"] = lock_sha256
    source = Path(meta["tokenspeed_source"])
    revision = subprocess.run(
        ["git", "-C", str(source), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    variant = " ".join(
        f"{k}={v}" for k, v in sorted(meta["server_env"].items()) if k.startswith("RECIPE_")
    )
    # The tools the job runs and the KV-capacity table its check reads, by path in a worktree others may
    # commit to: the job refuses to start when one is no longer the file it was emitted with.
    tools = [str(Path(__file__).resolve()), str(GPU_ADMISSION_PATH), str(meta["recipe"])]
    tools += [argv[i + 1] for i, word in enumerate(argv[:-1]) if word in ("--measure-tool", "--kv-table")]
    sums = "".join(f"{sha256_file(Path(tool))}  {tool}\n" for tool in dict.fromkeys(tools) if Path(tool).is_file())
    values = {
        "TOOL_CHECK": (
            "# The tools as emitted: refuse to start when one changed since (re-emit the job from a committed toolkit).\n"
            "if ! sha256sum --quiet -c - >&2 <<'TOOL_SUMS'\n" + sums + "TOOL_SUMS\n"
            "then log \"a tool changed since this job was emitted: re-emit it\"; exit 2; fi"
        ),
        "CONFIG": meta["config"],
        "CONFIG_SHA256": meta["config_sha256"],
        "RECIPE": meta["recipe"],
        "RECIPE_SHA256": meta["recipe_sha256"],
        "VARIANT": variant or "plain",
        "CLIENTS": (
            (" ".join(meta["selected_clients"]) + " (selected with --client)")
            if meta["selected_clients"]
            else "all configured: " + " ".join(c["name"] for c in meta["clients"])
        )
        + "".join(
            f"; {' '.join(c['name'] for c in spec['clients'])} added from {spec['file']} sha256 {spec['sha256']} "
            "(--add-client)"
            for spec in (meta.get("added_clients") or {}).get("files", [])
        )
        + "".join(
            f"; {name} AgentX profile {seconds} s (--client-duration)"
            for name, seconds in (meta.get("client_duration_overrides") or {}).items()
        )
        + "".join(
            f"; {name} EvalScope --eval-batch-size {n} (--client-eval-batch-size)"
            for name, n in (meta.get("client_eval_batch_size_overrides") or {}).items()
        )
        + "".join(
            f"; {name} InferenceX fast warmup as {fast['measure']} ({fast['variable']}={fast['value']}: "
            f"{fast['profile_s']} s profile, {fast['warmup_requests_per_lane']} warmup request per lane; "
            "--client-fast-warmup, a screen)"
            for name, fast in (meta.get("client_fast_warmup") or {}).items()
        )
        + "".join(
            f"; {name} AgentX warmup {warm['warmup_requests_per_lane']} requests per lane as {warm['measure']} "
            f"({warm['variable']}='{warm['value']}', the preset's {warm['preset_requests_per_lane']}; "
            "--client-warmup-requests, a screen)"
            for name, warm in (meta.get("client_warmup_requests") or {}).items()
        )
        + "".join(
            f"; {name} stopped {spec['seconds']:g} s after it starts as {spec['measure']} (--client-max-seconds, a cut "
            "screen; the next clients run)"
            for name, spec in (meta.get("client_max_seconds") or {}).items()
        ),
        "ENV_FILES": " ".join(q(str(p.resolve())) for p in args.env_file),
        "RUN_DIR": q(str(args.run_dir.resolve())),
        "GPU_COUNT": str(meta["gpu_count"]),
        "VENV": q(str(args.client_venv.resolve())) if args.client_venv else "''",
        "LOCK": q(str(lock)) if lock else "''",
        "LOCK_NOTE": f"{lock} sha256 {lock_sha256}" if lock else "none",
        "BANK": q(meta["token_corpus"]) if meta["token_corpus"] else "''",
        "CORPUS": q(str(CORPUS_PATH)),
        "TS_SRC": q(str(source)),
        "TS_REV": revision,
        "MODEL_PATH": q(meta["model_path"]),
        "TOKEN_COUNT": str(meta["token_corpus_spec"].get("token_count", 420000)),
        "MANAGE_SERVER": q(str(Path(__file__).resolve())),
        "TS_BIN_CHECK": ': "${TS_BIN:?TS_BIN (the ts launcher the recipe starts) must be set, e.g. by an --env-file}"'
        if meta["engine"] == "tokenspeed"
        else f"# {meta['engine']} recipe: it starts no ts (no TS_BIN needed)",
        # TokenSpeed's gateway/engine IPC sockets (tokenspeed cli/_proc.py zmq_socket_dir, SMG's serve.py) default to
        # /tmp/smg-zmq-<uid>, shared by every job of the user: the job puts them below its own TMPDIR (an explicit
        # SMG_ZMQ_SOCKET_DIR, e.g. from an --env-file, is kept), one directory per server port.
        "ZMQ_SOCKET_DIR": (
            "# TokenSpeed's IPC sockets (SMG_ZMQ_SOCKET_DIR, default /tmp/smg-zmq-<uid>) below the job's TMPDIR\n"
            f'export SMG_ZMQ_SOCKET_DIR="${{SMG_ZMQ_SOCKET_DIR:-${{TMPDIR:-/tmp}}/smg-zmq-{meta["server_port"]}}}"\n'
            '[ "${#SMG_ZMQ_SOCKET_DIR}" -le 80 ] || { log "SMG_ZMQ_SOCKET_DIR $SMG_ZMQ_SOCKET_DIR is longer than 80 '
            'bytes: its AF_UNIX socket paths would pass 107; point TMPDIR at a short path"; exit 2; }\n'
            'mkdir -p "$SMG_ZMQ_SOCKET_DIR" && log "SMG_ZMQ_SOCKET_DIR $SMG_ZMQ_SOCKET_DIR"\n'
        )
        if meta["engine"] == "tokenspeed"
        else "",
        # The toolkit port exports the amd-tracking checkout it was emitted with (the original needs none).
        "AMD_TRACKING_EXPORT": f"export AMD_TRACKING_ROOT={q(str(REPOSITORY_ROOT))}\n"
        if SERVING_TOOLS_ROOT is not None
        else "",
        "NEED_BANK": "1" if meta["need_token_corpus"] else "0",
        "NEED_VENV": "1" if meta["need_client_venv"] else "0",
        "DEADLINE": q(args.deadline_utc) if args.deadline_utc else "''",
        "DEADLINE_NOTE": (
            f"{args.deadline_utc} (emitted with --deadline-utc)"
            if args.deadline_utc
            else "none emitted"
        ),
        "RUN_ARGV": "".join(
            (" \\\n  " if word.startswith("--") else " ") + q(word)
            for word in argv + extra_step_argv(args.steps)
        ).lstrip(),
    }
    text = JOB
    for key, value in values.items():
        text = text.replace(f"@{key}@", value)
    unfilled = re.findall(r"@[A-Z_0-9]+@", text)
    if unfilled:
        raise AssertionError(f"unfilled job template fields {unfilled}")
    args.emit_job.parent.mkdir(parents=True, exist_ok=True)
    args.emit_job.write_text(text, encoding="utf-8")
    args.emit_job.chmod(0o755)
    return {
        **meta,
        "emitted_job": str(args.emit_job.resolve()),
        "emitted_job_sha256": sha256_file(args.emit_job),
    }


def server_status(args: argparse.Namespace) -> dict[str, object]:
    if not args.state_file.is_file():
        return {
            "schema_version": 1,
            "status": "missing",
            "state_file": str(args.state_file.resolve()),
        }
    state = json.loads(args.state_file.read_text(encoding="utf-8"))
    return {**state, "matched": process_matches(state)}


def main() -> None:
    args = parse_args()
    if args.command in ("run", "stop"):
        try:  # TRACED_STOP_RULE's options are checked before anything starts, not first at the stop
            traced_stop_settings(args)
        except ValueError as error:
            raise SystemExit(f"manage_server.py {args.command}: {error}") from None
    if args.command == "start":
        try:
            result = start_server(args)
        except HostMemoryShort as short:
            print(json.dumps({"status": short.status, "reason": short.reason}, sort_keys=True))
            raise SystemExit(HOST_MEMORY_EXIT_STATUS) from None
    elif args.command == "stop":
        result = stop_server(args)
    elif args.command == "guard":
        result = guard_server(args)
    elif args.command == "status":
        result = server_status(args)
    elif args.command == "infx-dataset-pin":
        try:
            result = infx_dataset_pin(args.inferencex.resolve(), args.revision)
        except ValueError as error:
            print(f"infx-dataset-pin: {error}", file=sys.stderr)
            raise SystemExit(4) from None
        args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    elif args.command == "gsm8k-dataset-pin":
        if not re.fullmatch(r"[0-9a-f]{40}", args.revision):
            raise SystemExit(f"gsm8k-dataset-pin: --revision {args.revision} is not a full 40-hex commit")
        try:
            result = gsm8k_dataset_pin_command(args.revision, args.dataset, args.config or GSM8K_DATASET_CONFIG,
                                               args.output.resolve())
        except ValueError as error:
            print(f"gsm8k-dataset-pin: {error}", file=sys.stderr)
            raise SystemExit(4) from None
        args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    elif args.command == "client-venv-check":
        same, lines = client_venv_check(args.venv, args.lock)
        for line in lines:
            print(line, file=sys.stderr)
        print("client venv freeze equals the lock" if same else "client venv differs from the lock")
        raise SystemExit(0 if same else 4)
    elif args.command == "host-memory-check":
        meta = json.loads(args.emit_json.read_text(encoding="utf-8"))
        gpus = [int(x) for x in args.gpus.split(",")] if args.gpus is not None else None
        result = host_memory_check_of_record(
            meta, gpus, args.scope, args.host_memory_need_bytes, args.host_memory_margin_bytes, args.gpu_count,
            args.gpu_topology_root.resolve(), args.node_root.resolve(), args.proc_root.resolve(), os.environ.copy())
        result["emit_json"] = str(args.emit_json.resolve())
        print(json.dumps(result, indent=2, sort_keys=True))
        raise SystemExit(HOST_MEMORY_EXIT_STATUS if result["check"]["status"] == "refused" else 0)
    elif args.command == "tree-check":
        environment = os.environ.copy()
        if args.ts_bin is not None:
            environment["TS_BIN"] = args.ts_bin
        pythonpath = args.pythonpath if args.pythonpath is not None else environment.get("PYTHONPATH", "")
        result = tree_check_verdict(args.tokenspeed_source, args.require_tokenspeed_commit,
                                    args.require_clean_tokenspeed, pythonpath, environment)
        print(json.dumps(result, indent=2, sort_keys=True))
        raise SystemExit(0 if result["verdict"] == "accepted" else 1)
    elif args.command == "infx-acceptance":
        result = infx_acceptance(args.result_dir.resolve(), args.inferencex.resolve(), args.engine)
        args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    elif args.command == "run":
        if args.config is not None and args.print_argv:
            print(json.dumps(config_print_argv(args), indent=2, sort_keys=True))
            return
        if args.config is not None and args.emit_job is not None:
            print(json.dumps(emit_job(args), indent=2, sort_keys=True))
            return
        if args.config is not None:
            argv, _ = config_run_argv(args)
            gpu_ids = args.gpu_ids or []
            args = parse_args(
                [
                    "run",
                    *argv,
                    *extra_step_argv(args.steps),
                    "--gpu-ids",
                    *(str(g) for g in gpu_ids),
                    *(["--deadline-utc", args.deadline_utc] if args.deadline_utc else []),
                    *(["--execute"] if args.execute else []),
                ]
            )
        result = run_job(args)
        print(json.dumps(result, indent=2, sort_keys=True))
        if args.execute and result["status"] in HOST_MEMORY_STATUSES:
            raise SystemExit(HOST_MEMORY_EXIT_STATUS)  # re-queue: the start ended for host memory
        if args.execute and (
            result["status"] != "ok" or not result["stop"].get("process_group_empty", True)
        ):
            raise SystemExit(1)
        return
    else:
        raise AssertionError(args.command)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
