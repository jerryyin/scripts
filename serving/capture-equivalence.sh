#!/usr/bin/env bash
# capture-equivalence.sh: before/after equivalence of a tree's serving tools. A capture runs the tree's tools on
# fixed dummy host inputs and writes their outputs to OUT_DIR; --compare tells two captures' records apart field
# by field. Extract the two trees (`git archive`) at one path in turn, capture each, then compare. No GPU, no
# server. The toolkit port of lightseekorg/amd-tracking skills/inference_engine/benchmark/scripts/
# capture-equivalence.sh at 312e8f3099daeebd3105280acee3369d1f104b16: its mode for an amd-tracking tree
# (AT_TREE) is unchanged; --toolkit, --decompose and --board capture a jerryyin/scripts tree; --compare covers them all.
#
# capture-equivalence.sh AT_TREE OUT_DIR: write, for an amd-tracking tree (a `git archive`
# extraction or a worktree), every TokenSpeed recipe's --print-argv record over the layouts and
# RECIPE_* variants the serving configurations, tests and SKILL.md use (OUT_DIR/argv/*.txt, stdout
# and stderr and exit code), and `manage_server.py run --config C --emit-job` of every serving
# configuration (OUT_DIR/emit/<model>__<config>.{job,out}). Host inputs are fixed dummies so two
# trees extracted at the same path give byte-comparable output. A recipe the tree does not have
# (an older tree) gets no argv/NAME.{txt,err,rc}, so --compare reports its records only-a/only-b.
# Each DeepSeek V4.1 Flash layout also gets RECIPE_CUDAGRAPH_DENSE_BS records relative to its per-rank
# capture cap, the variant.cudagraph_max_bs_per_rank of its own record at the default slots (ds-L-default)
# and at RECIPE_MAX_NUM_SEQS=RECIPE_CUDAGRAPH_MAX_BS=128 (ds-L-decode2): ds-L-dense-{1,7,cap,above-cap,abc}
# and the same with -seqs at 128, plus ds-L-dense-max-seqs (7 is min(7, cap); above-cap, the cap + 1,
# and abc are refusals). A record without that field (an older tree) gives no such records.
# It also starts every serving configuration's recipe on the server's start path with TS_BIN an
# env-printing stub (OUT_DIR/start/<model>__<config>.txt: the argv and the sorted environment the server
# would receive, once from a clean caller environment and once from one that also inherits every
# TOKENSPEED_PETIT_* and TOKENSPEED_DSV41_MONOKERNEL_* switch), the configuration's recipe_env and server_env set and its
# host_server_env given dummy paths. A configuration without a TokenSpeed recipe (no `recipe`, or one
# not named tokenspeed-*) gets no start record.
# No GPU, no server.
# Needs TS_SRC (a clean TokenSpeed checkout at TS_COMMIT) and TS_COMMIT (its full commit hash): the emission
# requires both. Beside the tree it writes the emitted jobs first to AT_TREE.jobs and the stub to AT_TREE.stub.
#
# capture-equivalence.sh --toolkit TK_TREE OUT_DIR: the same for a jerryyin/scripts tree (its serving/ port of
# manage_server.py and the reference-engine recipes): every serving/recipes/<model>/{vllm,sglang}-*.sh layout's
# --print-argv record over RECIPE_CONC (each override block and 3, which none has), RECIPE_SYNTHETIC_ACCEPTANCE
# (off, 3.51, a refused value) and the engine's opt-in logging variant (RECIPE_DECODE_LOG_INTERVAL /
# RECIPE_LOG_STATS_INTERVAL: off, 1, 40, a refused value), vLLM's RECIPE_ITERATION_DETAILS (on and a refused value at
# each RECIPE_CONC, ref-<layout>-c<C>-iter-{on,bad}) and RECIPE_STEP_RECORD
# (ref-<layout>-c<C>-step-{on,bad}), RECIPE_STATE_DIR (an absolute directory at each RECIPE_CONC,
# ref-<layout>-c<C>-state, and a refused relative one, ref-<layout>-state-relative), its default, its start-path
# refusal without MODEL_PATH (OUT_DIR/argv/ref-<layout>-*.{txt,err,rc}), and `serving/manage_server.py run --config C --recipe-root
# TK_TREE/serving/recipes --emit-job` of every serving/config/<model>/*.json (not the kv-capacity tables in
# serving/config/kv-capacity/), all clients and each client alone
# (OUT_DIR/emit/<model>__<config>[__<client>].{job,out}; jobs are written first to TK_TREE.jobs). Needs
# AMD_TRACKING_ROOT (the amd-tracking checkout the port uses) and TS_SRC (recorded as --tokenspeed-source). No
# start record: a reference recipe's start path is its supervisor's (serving/test_reference_recipes.py). A tree with
# the port of amd-tracking's TokenSpeed DeepSeek V4.1 Flash recipes (serving/recipes/deepseek-v4.1-flash/
# tokenspeed-dspark5-*.sh) also gets the amd-tracking-tree mode's ds-<layout>-* records of each ported layout
# (ds_records, with that mode's host dummies), which --compare against an amd-tracking-tree capture calls same-port,
# and the port's observability variants off, on and refused (obs_records, ds-<layout>-obs-*, only-b there); their
# start path is serving/test_tokenspeed_recipes.py's.
#
# capture-equivalence.sh --decompose TK_TREE OUT_DIR: the server-log decomposition of a jerryyin/scripts tree,
# tokenspeed/serving/e2e_decompose.py and every batch_log.py mode (dp-spread --tokens --json, line-gaps,
# round-sizes, interval-fit, dp-transitions, pressure and pressure --json, each with --engine
# tokenspeed|sglang|vllm, a refusal captured as any output; prefill; the bare event count), on each input: the tree's fixtures
# (tokenspeed/serving/fixtures/engine-logs/, fx-*), synthetic TokenSpeed logs the tree's log_fixtures.py writes
# to TK_TREE.logs (ts-*) and, when set, two reference-engine runs of serving/manage_server.py: SGLANG_RUN /
# VLLM_RUN (run directories) with SGLANG_CLIENT / VLLM_CLIENT (the infx-agentic client whose AIPerf artifacts give
# the window and the Prometheus export), and a TokenSpeed run, TS_RUN (a run directory with TS_CLIENT, or a kept
# point: server.stderr.log and aiperf/profile_export.jsonl) at TS_DECODE_LOG_INTERVAL (default 40), run-*.
# Each input also gets line-gaps over its window with --summary 0.5,1,5, and e2e_decompose.py --gap-table puts the
# decompositions side by side, the TokenSpeed ones first, with and without their pressure records (gap-*). e2e_decompose.py runs on each (--engine sglang / vllm with and
# without --server-metrics, --metrics-endpoint, tokenspeed), and its --parts-table, refusals and --help. Each
# output is OUT_DIR/decompose/NAME.{out,err,rc} (and NAME.json for --out-json); OUT_DIR/decompose-meta.json holds
# the tree's engine_logs SETTINGS and PARTS and the SHA-256 of each fixture, for --compare. TZ=America/New_York
# and --log-utc-offset=-05:00 are fixed.
#
# capture-equivalence.sh --board TK_TREE OUT_DIR: the GPU job records of a jerryyin/scripts tree's board/leased-job.sh
# and, inside its lease, board/gpu-job.sh, run under stand-ins, so a change to either is shown to leave its records
# and its calls unchanged. Four cases, each OUT_DIR/board/<case>/ with rec/ (the record directory), calls.log (every
# stand-in gpu-lease call's argv, `status` included, and the lock's `lock <argv>` line), stdout, stderr and rc: one
# (all eight GPUs, with the lock, the command exits 7), refused (the lease refused, 75), lockfail (the lock fails, 2)
# and sets (GPU_LEASE_SETS="0,1 2,3" with only 2,3 free, GPU_LEASE_POLL=0.2, the command exits 3; its calls.log
# sorted, since the requests run at once). The stand-ins are this file's tree's board/stand-ins/ (gpu-lease, the
# lock, broken-lock, smi for amd-smi and rocm-smi; board/test_leased_job.sh's), the lease granted after
# BOARD_LEASE_DELAY s (default 1, the stand-in's FAKE_LEASE_DELAY), and the capture's own df (fixed numbers), date
# (the clock fixed at @1800000000 unless -d is given), meminfo, NUMA node and vmstat files. TK_TREE's path, the
# scratch path and the process group (rec/pgid) are masked as <TREE>, <WORK> and <PGID>, so two trees' captures are
# byte-equal when their records are. Every other variable of the caller passes through, so a capture with an opt-in
# switch set (GPU_LEASE_WAIT_STATUS_EVERY_S, GPU_JOB_LEASE_STATUS_EVERY_S) shows what it adds; their samples
# depend on timing. Refused (exit 2) when OUT_DIR/board exists.
#
# capture-equivalence.sh --emit MANAGE_SERVER OUT_DIR CONFIG...: `MANAGE_SERVER run --config CONFIG --emit-job` of
# each serving configuration, all clients and each client alone (OUT_DIR/emit/<model>__<config>[__<client>].{job,out},
# <model> the configuration's directory), with the fixed dummy inputs of the amd-tracking-tree mode (--model-path
# /dummy/model, --client-venv /dummy/venv, --inferencex /dummy/inferencex, --run-dir /dummy/run/<model>/<config>,
# --require-tokenspeed-commit TS_COMMIT --require-clean-tokenspeed, --server-port EMIT_SERVER_PORT, default 32600;
# EMIT_SERVER_PORT=config leaves --server-port out, so each configuration emits at its own server.port)
# and --token-corpus /dummy/token-corpus where a matrix client reads one (EMIT_RECIPE_ROOT: --recipe-root). Capture the same configurations with two
# manage_server.py files, e.g. amd-tracking's (skills/inference_engine/benchmark/scripts/, in a `git archive`
# extraction) and this toolkit's port (serving/, with AMD_TRACKING_ROOT that extraction), and --compare them: every
# command the jobs run, server argv and environment included, is compared line by line. Needs TS_SRC and TS_COMMIT.
#
# capture-equivalence.sh --base-head MODE SRC BASE HEAD OUT_DIR: MODE (--toolkit, --decompose or --board) of two
# commits of a jerryyin/scripts repository SRC (a path or URL), each captured by its own capture-equivalence.sh on a
# detached clone at the one path OUT_DIR/tree in turn (this toolkit's testing/base_head.sh: the clone's TREE.jobs,
# TREE.logs and TREE.stub siblings removed before each side), into OUT_DIR/base/capture and OUT_DIR/head/capture
# (each side's output in OUT_DIR/<side>.{out,err,rc}); then `--compare OUT_DIR/base/capture OUT_DIR/head/capture
# --all-records`, whose output and exit status are this mode's, after base_head.sh's two "<side> <commit> exit N"
# lines. MODE's environment (AMD_TRACKING_ROOT, TS_SRC, SGLANG_RUN, ...) passes through to both captures. A capture
# that exits non-zero is named on stderr and nothing is compared (exit 1).
#
# capture-equivalence.sh --compare OUT_A OUT_B [NAME... | --all-records]: compare two captures field by field (no
# TS_SRC needed). It compares every argv/*.txt record, emit/*.job, start/*.txt, decompose/* file and file below
# board/ of the two, or only those named: a NAME is argv/NAME.txt, emit/<model>__<config> is
# emit/<model>__<config>.job, and decompose/FILE and board/PATH are that file. A board/ file is `same` (bytes equal),
# `differ` (followed by its first ten differing lines) or `only-a`/`only-b`. An argv record is
# `same` (bytes equal), `same-run` (the JSON records differ only in recipe_sha256/common_sha256, the
# digests of the recipe's scripts, so argv, env and variant are equal; for a record after argv and env lines,
# the --toolkit reference recipes', those lines are equal too), `same-port` (they differ only in recipe and
# common, the scripts' paths, and their digests: a recipe's port elsewhere, e.g. the toolkit's TokenSpeed recipes
# against amd-tracking's, with argv, env, variant and variant_id equal), `differ:<fields>` (the
# differing JSON keys; `differ:text` when either side is not a JSON object, or a reference recipe's argv or
# env lines differ), `differ:rc` (a same or
# same-run record whose argv/NAME.rc exit status differs) or `only-a`/`only-b`; a job
# is `same`, `same-run` (the jobs differ only in the sha256 of their `# recipe: PATH sha256 HEX ...`
# and `# config: PATH sha256 HEX` header lines, the digests of the recipe script and the serving
# configuration, and in the digests of its TOOL_SUMS lines, the SHA-256 the job checks each tool and table
# it runs against (their paths compared), so every command the job runs is equal: a configuration edit that
# changes no command, such as its description, or an edit of manage_server.py or gpu_admission.py, is same-run),
# `same-port` (the jobs are equal once, beyond same-run's masks, each side's recipe root, the directory holding
# <model>/<recipe> by its `# recipe:` header, is one token and the `--measure-tool` and TOOL_SUMS lines of sibling
# *-common.sh scripts of another engine than the recipe's are left out, those lines listed after the verdict:
# manage_server.py measures every sibling, and amd-tracking's recipe directory has ATOM's beside TokenSpeed's; the
# proof that `run --config C --recipe-root <toolkit>/serving/recipes` runs what amd-tracking's recipe root runs),
# `differ` (any
# other byte; followed by every differing line of the two jobs, headers' digests masked, `-` A's and `+` B's, at most
# 80) or `only-a`/`only-b`; a NAME in neither capture is `missing`. A NAME out/<model>__<config>
# compares the `recipe_argv` record of emit/<model>__<config>.out (the --print-argv record
# manage_server.py resolved for that configuration: its argv, env, variant and variant_id) with the
# argv records' verdicts (`differ:rc` when either side's .out ends in `rc=N`, N not 0: an emission that failed,
# each failed side named with its last error line, e.g. a TS_SRC that is no git checkout; `differ:text` when a side
# has no such record: an .out that is not UTF-8, holds no JSON object, or whose recipe_argv is not an object; `same-port` when the two records differ only in recipe,
# common and their digests); it is compared only when named, or with --all-records
# (in place of NAMEs), which compares every argv, emit, start, out, decompose and board record. A NAME
# start/<model>__<config> compares start/<model>__<config>.txt (`same` or `differ`). A decompose/ file is `same`
# (bytes equal), `same-text` (equal once the engine_logs SETTINGS values and PARTS cells that differ between the
# two captures' decompose-meta.json are each replaced by one token, both raw and JSON-escaped, and the line
# numbers of `File "...", line N` and `.sh: line N` are masked), `subset` (when the fixtures differ between the
# two meta files: a .json output on the fixtures, fx-* or e2e-fx-*, every non-null field of B equal to A's),
# `subset-text` (the .out beside such a `subset` .json), `differ` or `only-a`/`only-b`; a `differ` or
# `subset-text` is followed by its first ten differing lines (masked), a `subset` by its field counts, and the
# masked tokens are listed on a `masked texts:` line. It prints
# `<verdict> argv/<name>.txt` or `<verdict> emit/<name>.job` per job and per named record, and per
# unnamed argv, start, decompose or board record unless it is `same`; the last line is `counts <verdict>=<n>...`. Exit 0
# when every compared record is same, same-run, same-port, same-text, subset or subset-text, 1 otherwise, 2 on a
# usage error.
# `diff -r` of two OUT_DIRs is enough only when no recipe or common script changed between the trees: after
# such a change it flags every record of that recipe family, where --compare tells digest-only (same-run) apart.
set -euo pipefail
usage() {
  echo "usage: capture-equivalence.sh AT_TREE OUT_DIR | --toolkit TK_TREE OUT_DIR | --decompose TK_TREE OUT_DIR" \
    "| --board TK_TREE OUT_DIR | --emit MANAGE_SERVER OUT_DIR CONFIG... | --compare OUT_A OUT_B [NAME... | --all-records]"\
    "| --base-head --toolkit|--decompose|--board SRC BASE HEAD OUT_DIR" >&2
  exit 2
}
# toolkit TK_TREE OUT_DIR: the --toolkit capture (header)
toolkit() {
  local TK OUT R l f conc al log lv cfg
  TK="$(realpath "$1")"; OUT="$2"
  : "${AMD_TRACKING_ROOT:?AMD_TRACKING_ROOT: the amd-tracking checkout serving/manage_server.py uses}"
  : "${TS_SRC:?TS_SRC: the --tokenspeed-source the emitted jobs record}"
  mkdir -p "$OUT/argv" "$OUT/emit"
  R="$TK/serving/recipes"
  shopt -s nullglob  # a tree without an engine's layouts or without serving configurations captures none
  refrec() { # refrec NAME LAYOUT [VAR=VAL]*
    local name="$1" layout="$2" rc=0; shift 2
    env "$@" bash "$layout" --print-argv >"$OUT/argv/$name.txt" 2>"$OUT/argv/$name.err" || rc=$?
    echo "$rc" >"$OUT/argv/$name.rc"
  }
  for f in "$R"/*/vllm-*.sh "$R"/*/sglang-*.sh; do
    l="$(basename "$f" .sh)"
    [[ $l != *-common ]] || continue
    case $l in vllm-*) lv=RECIPE_LOG_STATS_INTERVAL ;; *) lv=RECIPE_DECODE_LOG_INTERVAL ;; esac
    # every concurrency any layout has an override block for, and 3, which none has
    for conc in 1 2 3 4 8 16 32 64 128 256 384 512 1024; do
      for al in off 3.51 high; do
        for log in off 1 40 0; do
          refrec "ref-$l-c$conc-al$al-log$log" "$f" MODEL_PATH=/dummy/model SERVER_HOST=127.0.0.1 SERVER_PORT=30000 \
            TMPDIR=/dummy/tmp RECIPE_CONC=$conc RECIPE_SYNTHETIC_ACCEPTANCE=$al $lv=$log
        done
      done
      # vLLM's opt-in per-step log (--enable-logging-iteration-details) and its refusal; the engine-printed
      # per-step record (RECIPE_STEP_RECORD) and its refusal
      if [[ $l == vllm-* ]]; then
        for log in on bad; do
          refrec "ref-$l-c$conc-iter-$log" "$f" MODEL_PATH=/dummy/model SERVER_HOST=127.0.0.1 SERVER_PORT=30000 \
            TMPDIR=/dummy/tmp RECIPE_CONC=$conc RECIPE_ITERATION_DETAILS=$log
          refrec "ref-$l-c$conc-step-$log" "$f" MODEL_PATH=/dummy/model SERVER_HOST=127.0.0.1 SERVER_PORT=30000 \
            TMPDIR=/dummy/tmp RECIPE_CONC=$conc RECIPE_STEP_RECORD=$log
        done
      fi
    done
    # the opt-in RECIPE_STATE_DIR (an absolute directory; a relative one is refused) at every concurrency
    for conc in 1 2 3 4 8 16 32 64 128 256 384 512 1024; do
      refrec "ref-$l-c$conc-state" "$f" MODEL_PATH=/dummy/model SERVER_HOST=127.0.0.1 SERVER_PORT=30000 \
        TMPDIR=/dummy/tmp RECIPE_CONC=$conc RECIPE_STATE_DIR=/dummy/state
    done
    refrec "ref-$l-state-relative" "$f" MODEL_PATH=/dummy/model SERVER_HOST=127.0.0.1 SERVER_PORT=30000 \
      TMPDIR=/dummy/tmp RECIPE_STATE_DIR=dummy/state
    refrec "ref-$l-default" "$f" MODEL_PATH=/dummy/model SERVER_HOST=127.0.0.1 SERVER_PORT=30000 TMPDIR=/dummy/tmp
    refrec "ref-$l-nomodel" "$f" -u MODEL_PATH SERVER_HOST=127.0.0.1 SERVER_PORT=30000 TMPDIR=/dummy/tmp
  done
  # the toolkit's port of amd-tracking's TokenSpeed DeepSeek V4.1 Flash recipes (serving/recipes/deepseek-v4.1-flash/
  # tokenspeed-dspark5-*.sh; none in an older tree): amd-tracking's ds-* list (ds_records, with the amd-tracking-tree
  # mode's host dummies, compared same-port against that mode's capture) and the port's own variants (obs_records)
  (
    export MODEL_PATH=/dummy/model DRAFT_MODEL_PATH=/dummy/draft SERVER_HOST=127.0.0.1 SERVER_PORT=30000
    export GPU_IDS=0,1,2,3,4,5,6,7 TS_BIN=/dummy/ts
    ds_records
    obs_records
  )
  # jobs are emitted at one path per tree (TK.jobs) so the emitted JSON's emitted_job is comparable
  local JOBS="$TK.jobs"; rm -rf "$JOBS"; mkdir -p "$JOBS"
  for cfg in "$TK"/serving/config/*/*.json; do
    [[ $cfg != */serving/config/kv-capacity/* ]] || continue  # kv-capacity tables (gpu_admission.py --kv-table)
    emit_clients "$TK/serving/manage_server.py" "$cfg" "$JOBS" "$OUT" --recipe-root "$R" --model-path /dummy/model \
      --tokenspeed-source "$TS_SRC" --inferencex /dummy/inferencex --server-port 30000
  done
}
# emit_clients MANAGE_SERVER CONFIG JOBS OUT_DIR ARG...: `MANAGE_SERVER run --config CONFIG --emit-job JOBS/NAME.job
# --run-dir /dummy/run/<model>/<config> ARG...` with all clients and with each client alone (--client), NAME
# <model>__<config>[__<client>], <model> CONFIG's directory; stdout and stderr, then rc=N, in OUT_DIR/emit/NAME.out,
# and the job moved to OUT_DIR/emit/ when JOBS is another directory. --toolkit and --emit share it.
emit_clients() {
  local ms="$1" c="$2" jobs="$3" out="$4" m b client n rc sel
  shift 4
  m="$(basename "$(dirname "$c")")"; b="$(basename "$c" .json)"
  for client in "" $(python3 -c 'import json, sys; print(" ".join(c["name"] for c in json.load(open(sys.argv[1]))["clients"]))' "$c"); do
    n="${m}__$b${client:+__$client}"; sel=()
    [[ -z $client ]] || sel=(--client "$client")
    rc=0
    python3 "$ms" run --config "$c" --emit-job "$jobs/$n.job" --run-dir "/dummy/run/$m/$b" "$@" "${sel[@]}" \
      >"$out/emit/$n.out" 2>&1 || rc=$?
    echo "rc=$rc" >>"$out/emit/$n.out"
    [[ $jobs == "$out/emit" || ! -f "$jobs/$n.job" ]] || mv "$jobs/$n.job" "$out/emit/"
  done
}
# emit MANAGE_SERVER OUT_DIR CONFIG...: the --emit capture (header)
emit() {
  local MS OUT c extra port
  MS="$(realpath "$1")"; OUT="$2"; shift 2
  port=(--server-port "${EMIT_SERVER_PORT:-32600}")
  [[ ${EMIT_SERVER_PORT:-} != config ]] || port=()  # each configuration's own server.port
  : "${TS_SRC:?TS_SRC: the clean TokenSpeed checkout the emitted jobs record}"
  : "${TS_COMMIT:?TS_COMMIT: its full commit, required by the emitted jobs}"
  mkdir -p "$OUT/emit"
  for c in "$@"; do
    c="$(realpath "$c")"
    extra=()
    grep -q '"prompt_source": *"random"' "$c" || extra+=(--token-corpus /dummy/token-corpus)
    emit_clients "$MS" "$c" "$OUT/emit" "$OUT" --model-path /dummy/model --tokenspeed-source "$TS_SRC" \
      --require-tokenspeed-commit "$TS_COMMIT" --require-clean-tokenspeed --client-venv /dummy/venv \
      --inferencex /dummy/inferencex "${port[@]}" \
      ${EMIT_RECIPE_ROOT:+--recipe-root "$EMIT_RECIPE_ROOT"} "${extra[@]}"
  done
}
# decompose TK_TREE OUT_DIR: the --decompose capture (header); a subshell, as it works from tokenspeed/serving
decompose() (
  T="$(realpath "$1")"; O="$(realpath -m "$2")/decompose"; META="$(realpath -m "$2")/decompose-meta.json"
  L="$T.logs"; mkdir -p "$O" "$L"
  export PYTHONDONTWRITEBYTECODE=1 TZ=America/New_York
  S="$T/tokenspeed/serving"; FX="$S/fixtures/engine-logs"
  cap() { # cap NAME CMD [ARG]*: stdout, stderr, exit status
    local n=$1 rc=0; shift
    "$@" >"$O/$n.out" 2>"$O/$n.err" || rc=$?
    echo "rc=$rc" >"$O/$n.rc"
  }
  cd "$S"
  # what --compare masks and whether the fixtures changed: the tree's SETTINGS and PARTS, each fixture's SHA-256
  python3 - "$META" <<'PY'
import hashlib, json, os, sys
sys.path.insert(0, ".")
import engine_logs
fx = "fixtures/engine-logs"
fixtures = {f: hashlib.sha256(open(os.path.join(fx, f), "rb").read()).hexdigest()
            for f in sorted(os.listdir(fx)) if os.path.isfile(os.path.join(fx, f))}
with open(sys.argv[1], "w") as out:
    json.dump({"settings": engine_logs.SETTINGS, "parts": engine_logs.PARTS, "fixtures": fixtures}, out, indent=1)
    out.write("\n")
PY
  python3 -c 'import sys; from pathlib import Path; sys.path.insert(0, "."); from log_fixtures import lockstep_engine_log, write_agentic_c1
d = Path(sys.argv[1]); lines, _ = lockstep_engine_log(1_800_000_000.0); d.joinpath("lockstep.log").write_text("".join(lines)); write_agentic_c1(d)' "$L"
  win() { # win PROFILE_EXPORT: NAME=START,END of its profiling window (e2e_decompose.aiperf_window)
    python3 -c 'import sys, datetime as dt; sys.path.insert(0, "."); from e2e_decompose import aiperf_window
s, e = aiperf_window(sys.argv[1]); f = lambda t: dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
print(f"profile={f(s)},{f(e)}")' "$1"
  }
  # the fixtures' windows: the cut AIPerf exports' profiling phase does not cover the fixture log slices, so fixed
  # ones (the sglang window as test_engine_logs.py's)
  python3 - "$L" <<'PY'
import json, sys
from pathlib import Path
d = Path(sys.argv[1])
def exp(p, t0, t1):
    recs = [{"metadata": {"benchmark_phase": "profiling", "request_start_ns": int(t0 * 1e9), "request_end_ns": int((t0 + 1) * 1e9)}},
            {"metadata": {"benchmark_phase": "profiling", "request_start_ns": int((t0 + 1) * 1e9), "request_end_ns": int(t1 * 1e9)}}]
    p.write_text("".join(json.dumps(r) + "\n" for r in recs))
exp(d / "pe-fx-sgl.jsonl", 1796277780.0 + 0.5, 1796277780.0 + 15.0)
exp(d / "pe-fx-vll.jsonl", 1796277253.0 - 1.0, 1796277253.0 + 21.0)
PY
  INPUTS=("fx-sgl|$FX/sglang-dp2tp2-batch-lines.log|w=2026-12-03T06:03:00Z,2026-12-03T06:03:17Z"
          "fx-vll|$FX/vllm-dp2-stats-lines.log|w=2026-12-03T05:54:12Z,2026-12-03T05:54:34Z"
          "ts-lock|$L/lockstep.log|w=2027-01-15T08:00:00Z,2027-01-15T08:02:00Z"
          "ts-agentic|$L/server.log|w=2027-01-15T08:00:00Z,2027-01-15T08:02:00Z")
  if [[ -n ${SGLANG_RUN:-} ]]; then
    SGA="$SGLANG_RUN/${SGLANG_CLIENT:?SGLANG_CLIENT: the infx-agentic client of SGLANG_RUN}/result/aiperf_artifacts"
    INPUTS+=("run-sgl|$SGLANG_RUN/server.stderr.log|$(win "$SGA/profile_export.jsonl")")
  fi
  if [[ -n ${VLLM_RUN:-} ]]; then
    VLA="$VLLM_RUN/${VLLM_CLIENT:?VLLM_CLIENT: the infx-agentic client of VLLM_RUN}/result/aiperf_artifacts"
    INPUTS+=("run-vll|$VLLM_RUN/server.stderr.log|$(win "$VLA/profile_export.jsonl")")
  fi
  if [[ -n ${TS_RUN:-} ]]; then  # a run directory with TS_CLIENT, else a kept point (aiperf/ beside the log)
    TSA="$TS_RUN/aiperf"; [[ -z ${TS_CLIENT:-} ]] || TSA="$TS_RUN/$TS_CLIENT/result/aiperf_artifacts"
    TSI=${TS_DECODE_LOG_INTERVAL:-40}
    INPUTS+=("run-ts|$TS_RUN/server.stderr.log|$(win "$TSA/profile_export.jsonl")")
  fi
  for spec in "${INPUTS[@]}"; do
    IFS='|' read -r n lg w <<<"$spec"
    for eng in tokenspeed sglang vllm; do
      E=(--engine "$eng" --log-utc-offset=-05:00)
      cap "$n-$eng-dp-spread" python3 batch_log.py dp-spread "$lg" --window "$w" --tokens --requests "${w%%=*}=100" --json "${E[@]}"
      cap "$n-$eng-line-gaps" python3 batch_log.py line-gaps 0.05 "$lg" "${E[@]}" --out-json "$O/$n-$eng-line-gaps.json"
      cap "$n-$eng-line-gaps-window" python3 batch_log.py line-gaps 0.05 "$lg" "${E[@]}" --window "${w#*=}" \
        --summary 0.5,1,5 --out-json "$O/$n-$eng-line-gaps-window.json"
      cap "$n-$eng-round-sizes" python3 batch_log.py round-sizes "$lg" --window "$w" "${E[@]}" --out-json "$O/$n-$eng-round-sizes.json"
      cap "$n-$eng-interval-fit" python3 batch_log.py interval-fit "$lg" --window "$w" "${E[@]}" --decode-log-interval 40 --out-json "$O/$n-$eng-interval-fit.json"
      cap "$n-$eng-dp-transitions" python3 batch_log.py dp-transitions "$lg" --window "$w" "${E[@]}"
      cap "$n-$eng-pressure" python3 batch_log.py pressure "$lg" --window "$w" "${E[@]}"
      cap "$n-$eng-pressure-json" python3 batch_log.py pressure "$lg" --window "$w" "${E[@]}" --json
    done
    cap "$n-prefill" python3 batch_log.py prefill "$lg" --window "$w" --prompt-tokens 8192 --requests 10
    cap "$n-count" python3 batch_log.py "$lg"
  done
  for eng in "" "--engine tokenspeed"; do
    k=${eng:+-explicit}
    # shellcheck disable=SC2086 # eng is empty or two words
    cap "e2e-ts-lock$k" python3 e2e_decompose.py $eng --log "$L/lockstep.log" --decode-log-interval 40 --step-table --markdown --out-json "$O/e2e-ts-lock$k.json"
    # shellcheck disable=SC2086
    cap "e2e-ts-agentic$k" python3 e2e_decompose.py $eng --log "$L/server.log" --window-from-aiperf "$L/profile_export.jsonl" --decode-log-interval 40 --step-table --predict-intvty --out-json "$O/e2e-ts-agentic$k.json"
  done
  SM="$FX/aiperf-server-metrics-sglang-dp2tp2.json"; VM="$FX/aiperf-server-metrics-vllm-dp2.json"
  cap e2e-fx-sgl python3 e2e_decompose.py --engine sglang --log "$FX/sglang-dp2tp2-batch-lines.log" --log-utc-offset=-05:00 --decode-log-interval 40 --window-from-aiperf "$L/pe-fx-sgl.jsonl" --server-metrics "$SM" --step-table --markdown --out-json "$O/e2e-fx-sgl.json"
  cap e2e-fx-vll python3 e2e_decompose.py --engine vllm --log "$FX/vllm-dp2-stats-lines.log" --log-utc-offset=-05:00 --window-from-aiperf "$L/pe-fx-vll.jsonl" --server-metrics "$VM" --out-json "$O/e2e-fx-vll.json"
  cap e2e-fx-vll-router python3 e2e_decompose.py --engine vllm --log "$FX/vllm-dp2-stats-lines.log" --log-utc-offset=-05:00 --window-from-aiperf "$L/pe-fx-vll.jsonl" --server-metrics "$VM" --metrics-endpoint 32300 --out-json "$O/e2e-fx-vll-router.json"
  if [[ -n ${SGLANG_RUN:-} ]]; then
    cap e2e-run-sgl python3 e2e_decompose.py --engine sglang --log "$SGLANG_RUN/server.stderr.log" --log-utc-offset=-05:00 --decode-log-interval 40 --window-from-aiperf "$SGA/profile_export.jsonl" --server-metrics "$SGA/server_metrics_export.json" --step-table --markdown --out-json "$O/e2e-run-sgl.json"
    cap e2e-run-sgl-noprom python3 e2e_decompose.py --engine sglang --log "$SGLANG_RUN/server.stderr.log" --log-utc-offset=-05:00 --decode-log-interval 40 --window-from-aiperf "$SGA/profile_export.jsonl" --out-json "$O/e2e-run-sgl-noprom.json"
    cap e2e-run-ts-on-sgl python3 e2e_decompose.py --engine tokenspeed --log "$SGLANG_RUN/server.stderr.log" --decode-log-interval 40 --window-from-aiperf "$SGA/profile_export.jsonl" --out-json "$O/e2e-run-ts-on-sgl.json"
    cap e2e-err-sgl-nointerval python3 e2e_decompose.py --engine sglang --log "$SGLANG_RUN/server.stderr.log"
  fi
  if [[ -n ${VLLM_RUN:-} ]]; then
    cap e2e-run-vll python3 e2e_decompose.py --engine vllm --log "$VLLM_RUN/server.stderr.log" --log-utc-offset=-05:00 --window-from-aiperf "$VLA/profile_export.jsonl" --server-metrics "$VLA/server_metrics_export.json" --out-json "$O/e2e-run-vll.json"
    cap e2e-run-vll-nometrics python3 e2e_decompose.py --engine vllm --log "$VLLM_RUN/server.stderr.log" --log-utc-offset=-05:00 --window-from-aiperf "$VLA/profile_export.jsonl" --out-json "$O/e2e-run-vll-nometrics.json"
    cap e2e-err-vll-step python3 e2e_decompose.py --engine vllm --log "$VLLM_RUN/server.stderr.log" --decode-log-interval 40 --step-table
  fi
  if [[ -n ${TS_RUN:-} ]]; then
    cap e2e-run-ts python3 e2e_decompose.py --engine tokenspeed --log "$TS_RUN/server.stderr.log" --decode-log-interval "$TSI" --window-from-aiperf "$TSA/profile_export.jsonl" --step-table --markdown --out-json "$O/e2e-run-ts.json"
    cap gap-run-ts python3 e2e_decompose.py --gap-table "run-ts=$O/e2e-run-ts.json,$O/run-ts-tokenspeed-pressure-json.out"
  fi
  # the gap table: every engine's decomposition beside the TokenSpeed one, with and without its pressure record
  G=(--gap-table "ts-agentic=$O/e2e-ts-agentic.json,$O/ts-agentic-tokenspeed-pressure-json.out"
     --gap-table "fx-sgl=$O/e2e-fx-sgl.json,$O/fx-sgl-sglang-pressure-json.out" --gap-table "fx-vll=$O/e2e-fx-vll.json")
  [[ -z ${SGLANG_RUN:-} ]] || G+=(--gap-table "run-sgl=$O/e2e-run-sgl.json")
  [[ -z ${VLLM_RUN:-} ]] || G+=(--gap-table "run-vll=$O/e2e-run-vll.json")
  [[ -z ${TS_RUN:-} ]] || G+=(--gap-table "run-ts=$O/e2e-run-ts.json")
  cap gap-table python3 e2e_decompose.py "${G[@]}"
  cap gap-table-nopressure python3 e2e_decompose.py --gap-table "ts-agentic=$O/e2e-ts-agentic.json" --gap-table "fx-sgl=$O/e2e-fx-sgl.json"
  cap e2e-parts python3 e2e_decompose.py --parts-table
  cap e2e-err-ts-metrics python3 e2e_decompose.py --log "$L/lockstep.log" --server-metrics x.json
  cap e2e-help python3 e2e_decompose.py --help
  for m in dp-spread line-gaps prefill round-sizes interval-fit dp-transitions pressure; do cap "help-$m" python3 batch_log.py "$m" --help; done
)
# board TK_TREE OUT_DIR: the --board capture (header); a subshell, as it sets the stand-ins' environment
board() (
  T="$(realpath "$1")"; O="$(realpath -m "$2")/board"
  SI="$(cd "$(dirname "${BASH_SOURCE[0]}")/../board/stand-ins" && pwd)"  # this file's tree's, not T's
  [[ ! -e $O ]] || { echo "capture-equivalence.sh --board: $O exists" >&2; exit 2; }
  real_date="$(command -v date)"
  W="$(realpath "$(mktemp -d)")"; trap 'rm -rf "$W"' EXIT  # its physical path, the one the records hold
  B="$W/bin"; mkdir -p "$B" "$W/node/node0" "$W/node/node1"
  cp "$SI/gpu-lease" "$SI/gpu-lock" "$SI/broken-lock" "$SI/smi" "$B/"
  cat >"$B/df" <<'S'
#!/usr/bin/env bash
case " $* " in
  *" --output=avail "*) printf 'Avail\n999999999999\n' ;;
  *) printf 'Filesystem 1B-blocks Used Available Use%% Mounted on\nstand-in 1999999999999 1000000000000 999999999999 50%% /\n' ;;
esac
S
  { echo '#!/usr/bin/env bash'
    echo 'for a in "$@"; do case $a in -d|--date|--date=*) exec '"$(printf %q "$real_date")"' "$@" ;; esac; done'
    echo 'exec '"$(printf %q "$real_date")"' -d @1800000000 "$@"'; } >"$B/date"
  chmod +x "$B"/*
  printf 'MemTotal: 100 kB\nMemFree: 50 kB\nMemAvailable: 60 kB\n' >"$W/meminfo"
  for n in 0 1; do
    printf 'Node %d MemFree: %d kB\nNode %d FilePages: %d kB\n' $n $((n + 10)) $n $((n + 20)) >"$W/node/node$n/meminfo"
  done
  printf 'pgscan_kswapd 1\ncompact_stall 2\nthp_fault_alloc 3\n' >"$W/vmstat"
  export PATH="$B:$PATH" GPU_LEASE_BIN="$B/gpu-lease" GPU_LEASE_PREFIX=capture- GPU_JOB_AMD_SMI="$B/smi" \
    GPU_JOB_ROCM_SMI="$B/smi" GPU_JOB_DF_PATH="$W" GPU_JOB_MIN_FREE_GB=0 GPU_JOB_MEMINFO="$W/meminfo" \
    GPU_JOB_NUMA_NODES="$W/node" GPU_JOB_VMSTAT="$W/vmstat" FAKE_LEASE_DELAY="${BOARD_LEASE_DELAY:-1}"
  unset HIP_VISIBLE_DEVICES GPU_LEASE_SETS GPU_LEASE_LOCK GPU_LEASE_NAME GPU_LEASE_WAIT GPU_LEASE_POLL \
    FAKE_FREE FAKE_LEASE_REFUSE FAKE_WAIT FAKE_LOCK_WAIT
  bcase() {  # bcase NAME [VAR=VAL]* -- COMMAND [ARG]*
    local name="$1" rc=0 envs=(); shift
    while [[ $1 != -- ]]; do envs+=("$1"); shift; done; shift
    mkdir -p "$W/$name"
    (cd "$W/$name" && env FAKE_LEASE_LOG="$W/$name/calls.log" FAKE_LOCK_LOG="$W/$name/calls.log" "${envs[@]}" \
      "$T/board/leased-job.sh" "$W/$name/rec" "$@" >stdout 2>stderr) || rc=$?
    echo "$rc" >"$W/$name/rc"
  }
  bcase one GPU_LEASE_LOCK="$B/gpu-lock" -- bash -c 'echo "hip=$HIP_VISIBLE_DEVICES c=$(ulimit -c)"; exit 7'
  bcase refused FAKE_LEASE_REFUSE=1 -- true
  bcase lockfail GPU_LEASE_LOCK="$B/broken-lock" -- true
  bcase sets GPU_LEASE_SETS="0,1 2,3" FAKE_FREE="2,3" GPU_LEASE_POLL=0.2 -- bash -c 'echo "hip=$HIP_VISIBLE_DEVICES"; exit 3'
  LC_ALL=C sort -o "$W/sets/calls.log" "$W/sets/calls.log"  # its requests run at once
  rm -rf "$B" "$W/node" "$W/meminfo" "$W/vmstat"
  for c in "$W"/*/; do [[ ! -f $c/rec/pgid ]] || echo "<PGID>" >"$c/rec/pgid"; done
  find "$W" -type f -print0 | xargs -0 sed -i -e "s#$W#<WORK>#g" -e "s#$T#<TREE>#g"
  mkdir -p "$O"; cp -a "$W"/. "$O"/
  echo "capture-equivalence.sh --board: $(find "$O" -type f | wc -l) files in $O"
)
# rec NAME RECIPE [VAR=VAL...]: RECIPE's --print-argv record under the caller's R (a recipe root) in the caller's
# OUT/argv/NAME.{txt,err,rc}, with the caller's exported host dummies; a recipe the tree does not have gets no
# record. The amd-tracking-tree mode and --toolkit (ds_records, obs_records) share it.
rec() { # rec NAME RECIPE [VAR=VAL...]; a recipe the tree does not have gets no record
  local name="$1" recipe="$2"; shift 2
  local rc=0
  [[ -f "$R/$recipe" ]] || return 0
  env "$@" bash "$R/$recipe" --print-argv >"$OUT/argv/$name.txt" 2>"$OUT/argv/$name.err" || rc=$?
  echo "$rc" >"$OUT/argv/$name.rc"
}
per_rank_cap() { # per_rank_cap RECORD: the record's variant.cudagraph_max_bs_per_rank, empty when it has none
  python3 - "$1" <<'PY'
import json, sys
try:
    cap = json.load(open(sys.argv[1]))["variant"]["cudagraph_max_bs_per_rank"]
except (OSError, ValueError, KeyError, TypeError):
    cap = None
if type(cap) is int and cap > 0:
    print(cap)
PY
}
# ds_records: every DeepSeek V4.1 Flash TokenSpeed layout's records under the caller's R (ds-<layout>-*: kv x chunk x
# aux x fusion x Petit switch, -default, -decode1..3, -forced, -envprint, -nogpu, the CASES list and the dense-capture
# records), the amd-tracking-tree mode's list; --toolkit runs it on the toolkit's port (serving/recipes), whose
# layouts are a subset, so --compare tells each port record from amd-tracking's (same-port)
ds_records() {
  local DS=deepseek-v4.1-flash l f kv chunk aux fusion sw n vars seqs base cap dense d
for l in tp4ep1 tp4ep4 tp8ep1 dp4ep4-petit dp8ep8-petit tp2ep1 dp2ep2 dp2tp2; do
  f="$DS/tokenspeed-dspark5-$l.sh"
  for kv in fp8 bf16; do
    rec "ds-$l-kv$kv" "$f" RECIPE_KV_CACHE_DTYPE=$kv
    for chunk in 1024 2048 2560 2624 2625 4096 4097 8192 32768; do
      rec "ds-$l-kv$kv-chunk$chunk" "$f" RECIPE_KV_CACHE_DTYPE=$kv RECIPE_PREFILL_CHUNK=$chunk
    done
    for aux in on off; do
      rec "ds-$l-kv$kv-aux$aux" "$f" RECIPE_KV_CACHE_DTYPE=$kv RECIPE_PETIT_SHARED_EXPERT_AUX_STREAM=$aux
      for chunk in 2560 4096; do
        rec "ds-$l-kv$kv-aux$aux-chunk$chunk" "$f" RECIPE_KV_CACHE_DTYPE=$kv RECIPE_PETIT_SHARED_EXPERT_AUX_STREAM=$aux RECIPE_PREFILL_CHUNK=$chunk
        for fusion in none fused; do
          rec "ds-$l-kv$kv-aux$aux-chunk$chunk-fusion$fusion" "$f" RECIPE_KV_CACHE_DTYPE=$kv RECIPE_PETIT_SHARED_EXPERT_AUX_STREAM=$aux RECIPE_PREFILL_CHUNK=$chunk RECIPE_PETIT_FUSION=$fusion
        done
      done
    done
    for sw in FUSE_PREP=on STAGE1_N128=on STAGE2_N128=on FUSE_POST=on TRACE=on; do
      rec "ds-$l-kv$kv-petit-${sw%%=*}" "$f" RECIPE_KV_CACHE_DTYPE=$kv RECIPE_PETIT_$sw
    done
  done
  rec "ds-$l-default" "$f"
  rec "ds-$l-decode1" "$f" RECIPE_PREFIX_CACHING=on RECIPE_NAN_DETECTION=on RECIPE_MAX_NUM_SEQS=6 RECIPE_CUDAGRAPH_MAX_BS=32 RECIPE_MAX_MODEL_LEN=65536
  rec "ds-$l-decode2" "$f" RECIPE_MAX_NUM_SEQS=128 RECIPE_CUDAGRAPH_MAX_BS=128
  rec "ds-$l-decode3" "$f" RECIPE_PREFIX_CACHING=on RECIPE_NAN_DETECTION=on RECIPE_MAX_NUM_SEQS=128 RECIPE_CUDAGRAPH_MAX_BS=32 RECIPE_MAX_MODEL_LEN=65536
  rec "ds-$l-forced" "$f" RECIPE_FORCE_REJECTED=1
  rec "ds-$l-envprint" "$f" RECIPE_PRINT_ARGV=1
  rec "ds-$l-nogpu" "$f" GPU_IDS=
  # session affinity, scheduler, prefill-graph, dense-capture and decode-monokernel variants: every accepted
  # value and every refusal (unset is -default)
  while read -r n vars; do
    # shellcheck disable=SC2086 # vars is a list of VAR=VAL words
    rec "ds-$l-$n" "$f" $vars
  done <<'CASES'
affinity-off RECIPE_SESSION_AFFINITY=off
affinity-corr RECIPE_SESSION_AFFINITY=correlation-id
affinity-bad RECIPE_SESSION_AFFINITY=hash
affinity-corr-seqs RECIPE_SESSION_AFFINITY=correlation-id RECIPE_MAX_NUM_SEQS=32 RECIPE_CUDAGRAPH_MAX_BS=32
sched-off RECIPE_MIXED_BATCH=off RECIPE_PREFILL_SINGLE_ROUND=off RECIPE_SHORT_PREFILL_FIRST=off RECIPE_PREFILL_DECODE_MIN_INTERVAL=default RECIPE_PREFILL_DECODE_INTERVAL=default RECIPE_MAX_CONSECUTIVE_PREFILL_ROUNDS=default RECIPE_PREFILL_ATTEMPT_INTERVAL=default RECIPE_PREFILL_ANY_ATTEMPT_INTERVAL=default RECIPE_DECODE_LOG_INTERVAL=default
mixed-on RECIPE_MIXED_BATCH=on
mixed-bad RECIPE_MIXED_BATCH=1
short-on RECIPE_SHORT_PREFILL_FIRST=on
short-bad RECIPE_SHORT_PREFILL_FIRST=yes
single-bad RECIPE_PREFILL_SINGLE_ROUND=true
single-alone RECIPE_PREFILL_SINGLE_ROUND=on
min-1 RECIPE_PREFILL_DECODE_MIN_INTERVAL=1
min-0 RECIPE_PREFILL_DECODE_MIN_INTERVAL=0
interval-4 RECIPE_PREFILL_DECODE_INTERVAL=4
interval-neg RECIPE_PREFILL_DECODE_INTERVAL=-1
rounds-alone RECIPE_MAX_CONSECUTIVE_PREFILL_ROUNDS=2
interval-4-rounds-2 RECIPE_PREFILL_DECODE_INTERVAL=4 RECIPE_MAX_CONSECUTIVE_PREFILL_ROUNDS=2
log-1 RECIPE_DECODE_LOG_INTERVAL=1
log-0 RECIPE_DECODE_LOG_INTERVAL=0
log-frac RECIPE_DECODE_LOG_INTERVAL=1.5
gate-8-32 RECIPE_PREFILL_ATTEMPT_INTERVAL=8 RECIPE_PREFILL_ANY_ATTEMPT_INTERVAL=32
gate-8-8-single RECIPE_PREFILL_ATTEMPT_INTERVAL=8 RECIPE_PREFILL_ANY_ATTEMPT_INTERVAL=8 RECIPE_PREFILL_SINGLE_ROUND=on
gate-attempt-alone RECIPE_PREFILL_ATTEMPT_INTERVAL=8
gate-any-alone RECIPE_PREFILL_ANY_ATTEMPT_INTERVAL=8
gate-8-4 RECIPE_PREFILL_ATTEMPT_INTERVAL=8 RECIPE_PREFILL_ANY_ATTEMPT_INTERVAL=4
gate-min RECIPE_PREFILL_ATTEMPT_INTERVAL=8 RECIPE_PREFILL_ANY_ATTEMPT_INTERVAL=8 RECIPE_PREFILL_DECODE_MIN_INTERVAL=1
gate-interval RECIPE_PREFILL_ATTEMPT_INTERVAL=8 RECIPE_PREFILL_ANY_ATTEMPT_INTERVAL=8 RECIPE_PREFILL_DECODE_INTERVAL=4
sched-all RECIPE_MIXED_BATCH=on RECIPE_PREFILL_DECODE_MIN_INTERVAL=2 RECIPE_SHORT_PREFILL_FIRST=on RECIPE_DECODE_LOG_INTERVAL=1
pgraph-off RECIPE_PREFILL_GRAPH=off RECIPE_PREFILL_GRAPH_MAX_TOKENS=default RECIPE_PREFILL_GRAPH_SIZES=default
pgraph-on RECIPE_PREFILL_GRAPH=on
pgraph-max RECIPE_PREFILL_GRAPH=on RECIPE_PREFILL_GRAPH_MAX_TOKENS=4096
pgraph-sizes RECIPE_PREFILL_GRAPH=on RECIPE_PREFILL_GRAPH_SIZES=512,1024,4096
pgraph-log RECIPE_PREFILL_GRAPH=on RECIPE_DECODE_LOG_INTERVAL=1
pgraph-bad RECIPE_PREFILL_GRAPH=yes
pgraph-max-alone RECIPE_PREFILL_GRAPH_MAX_TOKENS=4096
pgraph-max-over RECIPE_PREFILL_GRAPH=on RECIPE_PREFILL_GRAPH_MAX_TOKENS=16384
pgraph-sizes-desc RECIPE_PREFILL_GRAPH=on RECIPE_PREFILL_GRAPH_SIZES=1024,512
pgraph-sizes-over RECIPE_PREFILL_GRAPH=on RECIPE_PREFILL_GRAPH_MAX_TOKENS=2048 RECIPE_PREFILL_GRAPH_SIZES=1024,4096
lmonly-on RECIPE_LANGUAGE_MODEL_ONLY=on
lmonly-bad RECIPE_LANGUAGE_MODEL_ONLY=yes
pgraph-lmonly RECIPE_PREFILL_GRAPH=on RECIPE_LANGUAGE_MODEL_ONLY=on
seqs-odd RECIPE_MAX_NUM_SEQS=33
dense-default RECIPE_CUDAGRAPH_DENSE_BS=default
dense-8 RECIPE_CUDAGRAPH_DENSE_BS=8
dense-max RECIPE_CUDAGRAPH_DENSE_BS=max
dense-0 RECIPE_CUDAGRAPH_DENSE_BS=0
dense-over RECIPE_CUDAGRAPH_DENSE_BS=17
dense-8-seqs RECIPE_MAX_NUM_SEQS=128 RECIPE_CUDAGRAPH_MAX_BS=128 RECIPE_CUDAGRAPH_DENSE_BS=8
mono-off RECIPE_DECODE_MONOKERNEL=off RECIPE_MONOKERNEL_MOE=off RECIPE_MONOKERNEL_K2I=off RECIPE_MONOKERNEL_FUSED_ATTN=off
mono-on RECIPE_DECODE_MONOKERNEL=on
mono-moe RECIPE_DECODE_MONOKERNEL=on RECIPE_MONOKERNEL_MOE=on
mono-moe-k2i RECIPE_DECODE_MONOKERNEL=on RECIPE_MONOKERNEL_MOE=on RECIPE_MONOKERNEL_K2I=on
mono-k2i RECIPE_DECODE_MONOKERNEL=on RECIPE_MONOKERNEL_K2I=on
mono-fused-attn RECIPE_DECODE_MONOKERNEL=on RECIPE_MONOKERNEL_FUSED_ATTN=on
mono-all RECIPE_DECODE_MONOKERNEL=on RECIPE_MONOKERNEL_MOE=on RECIPE_MONOKERNEL_K2I=on RECIPE_MONOKERNEL_FUSED_ATTN=on
mono-cap2-dense RECIPE_DECODE_MONOKERNEL=on RECIPE_MAX_NUM_SEQS=2 RECIPE_CUDAGRAPH_MAX_BS=2 RECIPE_CUDAGRAPH_DENSE_BS=max
mono-bad RECIPE_DECODE_MONOKERNEL=1
mono-moe-alone RECIPE_MONOKERNEL_MOE=on
mono-k2i-alone RECIPE_MONOKERNEL_K2I=on
mono-fused-attn-alone RECIPE_MONOKERNEL_FUSED_ATTN=on
mono-stage-bad RECIPE_DECODE_MONOKERNEL=on RECIPE_MONOKERNEL_K2I=yes
CASES
  # RECIPE_CUDAGRAPH_DENSE_BS relative to the layout's per-rank capture cap, at its default slots (cap from
  # ds-$l-default) and at 128 (cap from ds-$l-decode2): 1, 7 or the cap if smaller, the cap, max (at 128
  # only; dense-max is the default-slot one), the cap + 1 and abc (both refused)
  for seqs in "" -seqs; do
    vars=(); base=default
    [[ -z $seqs ]] || { vars=(RECIPE_MAX_NUM_SEQS=128 RECIPE_CUDAGRAPH_MAX_BS=128); base=decode2; }
    cap="$(per_rank_cap "$OUT/argv/ds-$l-$base.txt")"
    [[ -n $cap ]] || continue
    dense=(1=1 7=$((cap < 7 ? cap : 7)) cap=$cap above-cap=$((cap + 1)) abc=abc)
    [[ -z $seqs ]] || dense+=(max=max)
    for d in "${dense[@]}"; do
      rec "ds-$l-dense-${d%%=*}$seqs" "$f" "${vars[@]}" RECIPE_CUDAGRAPH_DENSE_BS="${d#*=}"
    done
  done
done
}
# obs_records: the toolkit port's observability and serving-limit variants (tokenspeed-dspark5-common.sh
# recipe_apply_observability_variant) on each ported layout under the caller's R, every knob off, on and refused
# (ds-<layout>-obs-*; only a port that has them gets them, so they are only-b against amd-tracking), and the port's
# per-request prefill cap (RECIPE_LONG_PREFILL_TOKEN_THRESHOLD: ds-<layout>-obs-cap-*, default, set, at and above
# the step budget, 0 and a non-integer), Engram storage variants (RECIPE_ENGRAM_HOST_TABLE: ds-<layout>-obs-engram-*,
# on, off and a refused value; RECIPE_ENGRAM_HOST_TABLE_LAYOUT: ds-<layout>-obs-engram-layout-*, sharded, shared,
# auto, shared with the table off and a refused value; RECIPE_ENGRAM_IRIS_SHARDS: ds-<layout>-obs-engram-iris-*, on and
# off with the table off, on with the table on and a refused value), own RECIPE_SESSION_AFFINITY values
# (ds-<layout>-obs-affinity-{minload,p2c}: correlation-id-min-load and correlation-id-p2c-tokens; ds_records keeps
# amd-tracking's values of that variable) and
# serial shared expert (RECIPE_SHARED_EXPERT_SERIAL: ds-<layout>-obs-serial-*, on, off and a refused value) and live
# rebalancing (RECIPE_EPLB with its RECIPE_EPLB_* options: ds-<layout>-obs-eplb-*, off, on, every option, with the
# recorder, the trivial seed of RECIPE_EP_REDUNDANT_EXPERTS more slots, and three refusals, redundant experts without
# a placement or live rebalancing among them; RECIPE_EPLB_ROUTE_HASH: ds-<layout>-obs-eplb-route-hash-*, on and off
# with live rebalancing on, on without it and a refused value; RECIPE_EPLB_MIN_BALANCE_GAIN:
# ds-<layout>-obs-eplb-min-gain-*, 0.02 and default with live rebalancing on, 0.02 without it and a refused value; a
# layout without Gluon Petit refuses on) and the rebuilt DeepSeek V4.1 configuration (RECIPE_DSV41_REBUILT:
# ds-<layout>-obs-dsv41-rebuilt-*, on and off with the Engram table off, on with the table on by default, on with
# RECIPE_KV_E4M3=v41 and a refused value; RECIPE_DSV41_WO_A_FP8: ds-<layout>-obs-dsv41-woa-*, on alone, on with the
# rebuilt set and a refused value)
obs_records() {
  local DS=deepseek-v4.1-flash l f n vars url=http://127.0.0.1:30003/v1/traces
  for l in dp2tp2 tp2ep1 dp4ep4-petit dp8ep8-petit; do
    f="$DS/tokenspeed-dspark5-$l.sh"
    [[ -f "$R/$f" ]] && grep -q recipe_apply_observability_variant "$R/$DS/tokenspeed-dspark5-common.sh" || continue
    while read -r n vars; do
      # shellcheck disable=SC2086 # vars is a list of VAR=VAL words
      rec "ds-$l-obs-$n" "$f" $vars
    done <<CASES
off RECIPE_OTLP_TRACES_ENDPOINT=off RECIPE_TRACE_SAMPLE_RATIO=default RECIPE_LOG_REQUEST_STATS=off RECIPE_KVSTORE=off RECIPE_REQUEST_TIMEOUT_SECS=default RECIPE_DISABLE_RETRIES=off RECIPE_DIST_INIT_ADDR=default
otlp RECIPE_OTLP_TRACES_ENDPOINT=$url
otlp-ratio RECIPE_OTLP_TRACES_ENDPOINT=$url RECIPE_TRACE_SAMPLE_RATIO=0.25
otlp-ratio-0 RECIPE_OTLP_TRACES_ENDPOINT=$url RECIPE_TRACE_SAMPLE_RATIO=0
otlp-ratio-over RECIPE_OTLP_TRACES_ENDPOINT=$url RECIPE_TRACE_SAMPLE_RATIO=1.5
otlp-bad RECIPE_OTLP_TRACES_ENDPOINT=127.0.0.1:4317
ratio-alone RECIPE_TRACE_SAMPLE_RATIO=0.5
stats RECIPE_LOG_REQUEST_STATS=on
stats-bad RECIPE_LOG_REQUEST_STATS=1
kvstore RECIPE_KVSTORE=2
kvstore-0 RECIPE_KVSTORE=0
kvstore-bad RECIPE_KVSTORE=on
timeout RECIPE_REQUEST_TIMEOUT_SECS=3600
timeout-0 RECIPE_REQUEST_TIMEOUT_SECS=0
retries RECIPE_DISABLE_RETRIES=on
retries-bad RECIPE_DISABLE_RETRIES=yes
dist RECIPE_DIST_INIT_ADDR=127.0.0.1:29910
dist-env RECIPE_DIST_INIT_ADDR=127.0.0.1:29910 DIST_INIT_ADDR=127.0.0.1:31000
dist-bad RECIPE_DIST_INIT_ADDR=127.0.0.1:80
all RECIPE_OTLP_TRACES_ENDPOINT=$url RECIPE_TRACE_SAMPLE_RATIO=0.5 RECIPE_LOG_REQUEST_STATS=on RECIPE_KVSTORE=2 RECIPE_REQUEST_TIMEOUT_SECS=3600 RECIPE_DISABLE_RETRIES=on RECIPE_DIST_INIT_ADDR=127.0.0.1:29910
all-agentic RECIPE_OTLP_TRACES_ENDPOINT=$url RECIPE_LOG_REQUEST_STATS=on RECIPE_METRICS=on RECIPE_SYNTHETIC_ACCEPTANCE=3.51 RECIPE_IDLE_CONNECTION_TIMEOUT=900 RECIPE_REQUEST_TIMEOUT_SECS=3600
cap-default RECIPE_LONG_PREFILL_TOKEN_THRESHOLD=default
cap-512 RECIPE_LONG_PREFILL_TOKEN_THRESHOLD=512
cap-at-chunk RECIPE_PREFILL_CHUNK=1024 RECIPE_LONG_PREFILL_TOKEN_THRESHOLD=1024
cap-sched RECIPE_MIXED_BATCH=on RECIPE_DECODE_LOG_INTERVAL=1 RECIPE_LONG_PREFILL_TOKEN_THRESHOLD=512
cap-above-chunk RECIPE_PREFILL_CHUNK=1024 RECIPE_LONG_PREFILL_TOKEN_THRESHOLD=1025
cap-0 RECIPE_LONG_PREFILL_TOKEN_THRESHOLD=0
cap-bad RECIPE_LONG_PREFILL_TOKEN_THRESHOLD=8k
engram-on RECIPE_ENGRAM_HOST_TABLE=on
engram-off RECIPE_ENGRAM_HOST_TABLE=off
engram-bad RECIPE_ENGRAM_HOST_TABLE=sharded
engram-layout-sharded RECIPE_ENGRAM_HOST_TABLE_LAYOUT=sharded
engram-layout-shared RECIPE_ENGRAM_HOST_TABLE_LAYOUT=shared
engram-layout-auto RECIPE_ENGRAM_HOST_TABLE_LAYOUT=auto
engram-layout-off RECIPE_ENGRAM_HOST_TABLE=off RECIPE_ENGRAM_HOST_TABLE_LAYOUT=shared
engram-layout-bad RECIPE_ENGRAM_HOST_TABLE_LAYOUT=interleave
engram-iris-on RECIPE_ENGRAM_HOST_TABLE=off RECIPE_ENGRAM_IRIS_SHARDS=on
engram-iris-off RECIPE_ENGRAM_HOST_TABLE=off RECIPE_ENGRAM_IRIS_SHARDS=off
engram-iris-table-on RECIPE_ENGRAM_IRIS_SHARDS=on
engram-iris-bad RECIPE_ENGRAM_HOST_TABLE=off RECIPE_ENGRAM_IRIS_SHARDS=1
affinity-minload RECIPE_SESSION_AFFINITY=correlation-id-min-load
affinity-p2c RECIPE_SESSION_AFFINITY=correlation-id-p2c-tokens
serial-on RECIPE_SHARED_EXPERT_SERIAL=on
serial-off RECIPE_SHARED_EXPERT_SERIAL=off
serial-bad RECIPE_SHARED_EXPERT_SERIAL=1
eplb-off RECIPE_EPLB=off RECIPE_EPLB_WINDOW=default RECIPE_EPLB_LAYERS_PER_CHUNK=default RECIPE_EPLB_ALGORITHM=auto RECIPE_EPLB_BALANCE_DRAFT=off
eplb-on RECIPE_EPLB=on RECIPE_EPLB_INTERVAL=1000
eplb-all RECIPE_EPLB=on RECIPE_EPLB_INTERVAL=1000 RECIPE_EPLB_WINDOW=200 RECIPE_EPLB_LAYERS_PER_CHUNK=4 RECIPE_EPLB_ALGORITHM=deepseek RECIPE_EPLB_BALANCE_DRAFT=on
eplb-record RECIPE_EPLB=on RECIPE_EPLB_INTERVAL=1000 RECIPE_EXPERT_LOAD_RECORD=on
eplb-no-interval RECIPE_EPLB=on
eplb-option-alone RECIPE_EPLB_WINDOW=200
eplb-seed-trivial RECIPE_EPLB=on RECIPE_EPLB_INTERVAL=1000 RECIPE_EP_REDUNDANT_EXPERTS=32
eplb-redundant-alone RECIPE_EP_REDUNDANT_EXPERTS=32
eplb-route-hash-on RECIPE_EPLB=on RECIPE_EPLB_INTERVAL=1000 RECIPE_EP_REDUNDANT_EXPERTS=32 RECIPE_EPLB_ROUTE_HASH=on
eplb-route-hash-off RECIPE_EPLB=on RECIPE_EPLB_INTERVAL=1000 RECIPE_EP_REDUNDANT_EXPERTS=32 RECIPE_EPLB_ROUTE_HASH=off
eplb-route-hash-alone RECIPE_EPLB_ROUTE_HASH=on
eplb-route-hash-bad RECIPE_EPLB=on RECIPE_EPLB_INTERVAL=1000 RECIPE_EPLB_ROUTE_HASH=1
eplb-min-gain-on RECIPE_EPLB=on RECIPE_EPLB_INTERVAL=1000 RECIPE_EP_REDUNDANT_EXPERTS=32 RECIPE_EPLB_MIN_BALANCE_GAIN=0.02
eplb-min-gain-default RECIPE_EPLB=on RECIPE_EPLB_INTERVAL=1000 RECIPE_EP_REDUNDANT_EXPERTS=32 RECIPE_EPLB_MIN_BALANCE_GAIN=default
eplb-min-gain-alone RECIPE_EPLB_MIN_BALANCE_GAIN=0.02
eplb-min-gain-bad RECIPE_EPLB=on RECIPE_EPLB_INTERVAL=1000 RECIPE_EPLB_MIN_BALANCE_GAIN=1e-2
dsv41-rebuilt-on RECIPE_ENGRAM_HOST_TABLE=off RECIPE_ENGRAM_IRIS_SHARDS=on RECIPE_DSV41_REBUILT=on
dsv41-rebuilt-off RECIPE_ENGRAM_HOST_TABLE=off RECIPE_DSV41_REBUILT=off RECIPE_DSV41_WO_A_FP8=off
dsv41-rebuilt-table-on RECIPE_DSV41_REBUILT=on
dsv41-rebuilt-kv-v41 RECIPE_ENGRAM_HOST_TABLE=off RECIPE_DSV41_REBUILT=on RECIPE_KV_E4M3=v41
dsv41-rebuilt-bad RECIPE_ENGRAM_HOST_TABLE=off RECIPE_DSV41_REBUILT=1
dsv41-woa-on RECIPE_DSV41_WO_A_FP8=on
dsv41-woa-rebuilt RECIPE_ENGRAM_HOST_TABLE=off RECIPE_ENGRAM_IRIS_SHARDS=on RECIPE_DSV41_REBUILT=on RECIPE_DSV41_WO_A_FP8=on
dsv41-woa-bad RECIPE_DSV41_WO_A_FP8=1
CASES
  done
}
# base_head MODE SRC BASE HEAD OUT: the --base-head mode (header)
base_head() {
  local mode="$1" src="$2" base="$3" head="$4" out="$5" side
  case $mode in --toolkit|--decompose|--board) ;; *) usage ;; esac
  # shellcheck disable=SC2016 # expanded by the side's shell, where base_head.sh sets them
  bash "$(dirname "${BASH_SOURCE[0]}")/../testing/base_head.sh" "$src" "$base" "$head" "$out" -- bash -c \
    'bash "$BASE_HEAD_TREE/serving/capture-equivalence.sh" "$1" "$BASE_HEAD_TREE" "$BASE_HEAD_OUT/capture"' _ "$mode"
  for side in base head; do
    if [[ $(cat "$out/$side.rc") != 0 ]]; then
      echo "capture-equivalence.sh --base-head: the $side capture exited $(cat "$out/$side.rc") ($out/$side.err:" \
        "$(tail -n 1 "$out/$side.err"))" >&2
      exit 1
    fi
  done
  main --compare "$out/base/capture" "$out/head/capture" --all-records
}
# The body is one function that the last line runs, so bash has read the whole file before any of it
# runs: a checkout or commit that rewrites this file while a job runs does not change that job.
main() {
if [[ "${1:-}" == --compare ]]; then
  shift
  exec python3 - "$@" <<'PY'
import difflib, json, os, re, sys
if len(sys.argv) < 3 or not all(os.path.isdir(d) for d in sys.argv[1:3]):
    print("usage: capture-equivalence.sh --compare OUT_A OUT_B [NAME...] (two capture directories)",
          file=sys.stderr)
    sys.exit(2)
a, b, names = sys.argv[1], sys.argv[2], sys.argv[3:]
all_records = "--all-records" in names  # every record of every kind, out/ included, none named
if all_records:
    if names != ["--all-records"]:
        print("capture-equivalence.sh --compare: --all-records takes no NAME", file=sys.stderr)
        sys.exit(2)
    names = []
HASH_ONLY = {"recipe_sha256", "common_sha256"}  # file digests: argv/env/variant decide the run
PORT_ONLY = HASH_ONLY | {"recipe", "common"}  # a recipe's port elsewhere: its files' places and digests
def record_verdict(ja, jb):  # two differing JSON records (a recipe's --print-argv or an --emit-job stdout's recipe_argv)
    fields = sorted(k for k in set(ja) | set(jb) if ja.get(k) != jb.get(k))
    return ("same-run" if set(fields) <= HASH_ONLY else "same-port" if set(fields) <= PORT_ONLY
            else "differ:" + ",".join(fields))
# an emitted job's recipe and config headers: the digests of the recipe script and the serving configuration
# are comments, the job body decides the run; only the leading comment block (the header) is masked
HEADER_DIGEST = re.compile(rb"^(# (?:recipe|config): .* sha256 )[0-9a-f]{64}(?= |$)", re.M)
TOOL_SUMS_BLOCK = re.compile(rb"(<<'TOOL_SUMS'\n)(.*?)(^TOOL_SUMS$)", re.M | re.S)
TOOL_SUM_DIGEST = re.compile(rb"^[0-9a-f]{64}(?=  \S)", re.M)
def job_body(raw):  # the job with its digests masked: the header's, and each TOOL_SUMS line's (its path kept)
    head = re.match(rb"(?:#[^\n]*\n)*", raw).group(0)
    body = TOOL_SUMS_BLOCK.sub(lambda m: m.group(1) + TOOL_SUM_DIGEST.sub(b"<sha256>", m.group(2)) + m.group(3),
                               raw[len(head):])
    return HEADER_DIGEST.sub(rb"\1<sha256>", head) + body
# same-port (an emitted job): the same job once each side's recipe root (the directory holding <model>/<recipe>, from
# its "# recipe:" header) is one token and the --measure-tool and TOOL_SUMS lines of sibling *-common.sh scripts of
# other engines than the recipe's (manage_server.py measures every sibling; amd-tracking's directory has ATOM's, the
# toolkit's has none) are left out, those lines listed
RECIPE_HEADER = re.compile(rb"^# recipe: (\S+) sha256 ", re.M)
def port_body(raw):  # (the job with its digests and recipe root masked, the other engines' sibling lines dropped)
    body = job_body(raw)
    found = RECIPE_HEADER.search(raw)
    if not found:
        return body, []
    recipe = found.group(1)
    root = os.path.dirname(os.path.dirname(recipe))
    engine = os.path.basename(recipe).split(b"-", 1)[0]
    body = body.replace(root + b"/", b"<recipe-root>/")
    sibling = re.compile(rb"<recipe-root>/[^/\s']+/([A-Za-z0-9_]+)-[^/\s']*-common\.sh")
    kept, dropped = [], []
    for line in body.split(b"\n"):
        other = sibling.search(line)
        (dropped if other and other.group(1) != engine else kept).append(line)
    return b"\n".join(kept), [line.decode(errors="replace").strip() for line in dropped]
def load(path):
    with open(path, "rb") as f:
        return f.read()
def record(raw):
    try:
        return json.loads(raw.decode().strip())
    except ValueError:
        return None
def rel(sub):
    files = set()
    for side in (a, b):
        d = os.path.join(side, sub)
        if os.path.isdir(d):
            files |= set(os.listdir(d))
    return files
named_jobs = [n[len("emit/"):] + ".job" for n in names if n.startswith("emit/")]
named_out = [n[len("out/"):] + ".out" for n in names if n.startswith("out/")]
if all_records:
    named_out = sorted(f for f in rel("emit") if f.endswith(".out"))
named_start = [n[len("start/"):] + ".txt" for n in names if n.startswith("start/")]
named_dec = [n[len("decompose/"):] for n in names if n.startswith("decompose/")]
named_board = [n[len("board/"):] for n in names if n.startswith("board/")]
named_argv = [n + ".txt" for n in names if not n.startswith(("emit/", "out/", "start/", "decompose/", "board/"))]
starts = named_start if names else sorted(f for f in rel("start") if f.endswith(".txt"))
argv = named_argv if names else sorted(f for f in rel("argv") if f.endswith(".txt"))
jobs = named_jobs if names else sorted(f for f in rel("emit") if f.endswith(".job"))
decs = named_dec if names else sorted(rel("decompose"))
def walk(sub):  # every file below sub/ of either capture, by its path relative to sub/
    files = set()
    for side in (a, b):
        top = os.path.join(side, sub)
        for d, _, fs in os.walk(top):
            files |= {os.path.relpath(os.path.join(d, f), top) for f in fs}
    return files
boards = named_board if names else sorted(walk("board"))
def out_rc(raw):  # (N of the .out's last line rc=N, its last line before it that is not blank) or (None, "")
    lines = [line.strip() for line in raw.decode(errors="replace").splitlines() if line.strip()]
    m = re.fullmatch(r"rc=(\d+)", lines[-1]) if lines else None
    return (int(m.group(1)), lines[-2][:200] if len(lines) > 1 else "") if m else (None, "")
def out_record(raw):  # the recipe_argv record of a manage_server.py --emit-job stdout (.out)
    try:  # not UTF-8, no JSON value, or a last value that is not an object: no record
        text = raw.decode()
        doc = json.loads(text[: text.rindex("}") + 1])
    except ValueError:
        return None
    record = doc.get("recipe_argv") if isinstance(doc, dict) else None
    return json.dumps(record, sort_keys=True).encode() if isinstance(record, dict) else None
# decompose/: each capture's decompose-meta.json (its tree's engine_logs SETTINGS and PARTS, its fixtures' SHA-256)
def meta(side):
    try:
        with open(os.path.join(side, "decompose-meta.json")) as f:
            doc = json.load(f)
    except (OSError, ValueError):
        return {}
    return doc if isinstance(doc, dict) else {}
ma, mb = meta(a), meta(b)
sa, sb = ma.get("settings") or {}, mb.get("settings") or {}
texts = [(sa[k], sb.get(k), f"<SETTINGS:{k}>") for k in sa if sa[k] != sb.get(k)]
texts += [(ca, cb, f"<PARTS:{i}:{j}>") for i, (ra, rb) in enumerate(zip(ma.get("parts") or [], mb.get("parts") or []))
          for j, (ca, cb) in enumerate(zip(ra, rb)) if ca != cb]
fixtures_changed = ma.get("fixtures") != mb.get("fixtures")
LINE = re.compile(r'((?:File "[^"]+", line |\.sh: line ))\d+')
def mask(text, side):  # side 0 is A, 1 is B
    for t in texts:
        if isinstance(t[side], str) and t[side]:
            text = text.replace(json.dumps(t[side])[1:-1], t[2]).replace(t[side], t[2])
    return LINE.sub(r"\1N", text)
def flat(x, p=""):
    if isinstance(x, dict):
        return {k2: v2 for k, v in x.items() for k2, v2 in flat(v, f"{p}/{k}").items()}
    if isinstance(x, list):
        return {k2: v2 for i, v in enumerate(x) for k2, v2 in flat(v, f"{p}[{i}]").items()}
    return {p: x}
def lines_differ(ta, tb):
    return list(difflib.unified_diff(mask(ta, 0).splitlines(), mask(tb, 1).splitlines(), lineterm="", n=0))[2:12]
def decompose_verdict(f, ra, rb):  # (verdict, detail lines) of two differing decompose/ files
    ta, tb = ra.decode(errors="replace"), rb.decode(errors="replace")
    if ta == tb:
        return "same", []
    if mask(ta, 0) == mask(tb, 1):
        return "same-text", []
    on_fixtures = fixtures_changed and f.startswith(("fx-", "e2e-fx-"))
    if on_fixtures and f.endswith(".json"):
        try:
            fa, fb = flat(json.loads(mask(ta, 0))), flat(json.loads(mask(tb, 1)))
        except ValueError:
            return "differ", lines_differ(ta, tb)
        off = [k for k, x in fb.items() if x is not None and fa.get(k, "<absent>") != x]
        return ("subset" if not off else "differ"), [
            f"non-null fields of B {sum(x is not None for x in fb.values())} of {len(fb)}, A has {len(fa)}"
            + (f"; unequal {off[:10]}" if off else "")]
    if on_fixtures and f.endswith(".out") and verdict("decompose", f[: -len(".out")] + ".json")[0] == "subset":
        return "subset-text", lines_differ(ta, tb)  # the summary of a JSON output that is a subset
    return "differ", lines_differ(ta, tb)
def verdict(sub, f):  # (verdict, detail lines) of one record
    pa, pb = (os.path.join(side, "emit" if sub == "out" else sub, f) for side in (a, b))
    if not os.path.exists(pa) and not os.path.exists(pb):
        return "missing", []  # a NAME in neither capture
    if not os.path.exists(pa) or not os.path.exists(pb):
        return ("only-a" if os.path.exists(pa) else "only-b"), []
    ra, rb = load(pa), load(pb)
    if sub == "out":
        failed = [(side, rc, err) for side, (rc, err) in zip("ab", (out_rc(ra), out_rc(rb))) if rc not in (None, 0)]
        if failed:  # an emission that failed on either side is named, not compared (r2-tk-fix2)
            return "differ:rc", [f"emission failed in {side}: rc={rc}" + (f": {err}" if err else "")
                                 for side, rc, err in failed]
        ra, rb = out_record(ra) or b"", out_record(rb) or b""
        if not (ra and rb):
            return "differ:text", []
        # argv, env, variant and variant_id equal: same-run when only the digests differ (as for an argv
        # record), same-port when the recipe's files are elsewhere
        v = record_verdict(json.loads(ra), json.loads(rb)) if ra != rb else "same"
        if v in ("same-run", "same-port"):
            return v, []
    if ra == rb:
        v = "same"
    elif sub == "decompose":
        return decompose_verdict(f, ra, rb)
    elif sub == "board":  # a board record or stand-in call log: bytes, then its first ten differing lines
        return "differ", list(difflib.unified_diff(ra.decode(errors="replace").splitlines(),
                                                   rb.decode(errors="replace").splitlines(), lineterm="", n=0))[2:12]
    elif sub == "emit":
        if job_body(ra) == job_body(rb):
            v = "same-run"
        elif port_body(ra)[0] == port_body(rb)[0]:
            v = "same-port"
            da, db = port_body(ra)[1], port_body(rb)[1]
            return v, ([f"other engines' sibling lines left out: a {len(da)}, b {len(db)}"]
                       + [f"-{d}" for d in da] + [f"+{d}" for d in db])
        else:  # every differing line of the two jobs (headers' digests masked), A's "-", B's "+"
            diff = list(difflib.unified_diff(job_body(ra).decode(errors="replace").splitlines(),
                                             job_body(rb).decode(errors="replace").splitlines(), lineterm="", n=0))
            lines = [d for d in diff[2:] if not d.startswith("@@")]
            return "differ", lines[:80] + ([f"... {len(lines) - 80} more"] if len(lines) > 80 else [])
    elif sub == "start":
        v = "differ"
    else:
        ja, jb = record(ra), record(rb)
        if not isinstance(ja, dict) or not isinstance(jb, dict):
            # a reference recipe's --print-argv: argv and env lines, then the record as the last line
            la, lb = ra.rstrip(b"\n").rsplit(b"\n", 1), rb.rstrip(b"\n").rsplit(b"\n", 1)
            if len(la) == len(lb) == 2 and la[0] == lb[0]:
                ja, jb = record(la[1]), record(lb[1])
        v = record_verdict(ja, jb) if isinstance(ja, dict) and isinstance(jb, dict) else "differ:text"
    if sub == "argv" and v in ("same", "same-run", "same-port"):
        # the exit status beside the record (argv/NAME.rc), where both captures have one
        rca, rcb = (os.path.join(side, "argv", f[: -len(".txt")] + ".rc") for side in (a, b))
        if os.path.exists(rca) and os.path.exists(rcb) and load(rca) != load(rcb):
            v = "differ:rc"
    return v, []
counts, bad = {}, False
for sub, files in (("argv", argv), ("emit", jobs), ("out", named_out), ("start", starts), ("decompose", decs),
                    ("board", boards)):
    for f in files:
        v, detail = verdict(sub, f)
        if names or sub == "emit" or v != "same":
            print(f"{v} {sub}/{f}")
            for line in detail:
                print("    " + (line if sub == "emit" else line[:300]))
        key = v.split(":")[0]
        counts[key] = counts.get(key, 0) + 1
        bad |= key not in ("same", "same-run", "same-port", "same-text", "subset", "subset-text")
if decs:
    print("masked texts: " + " ".join(t[2] for t in texts))
print("counts " + " ".join(f"{k}={v}" for k, v in sorted(counts.items())))
sys.exit(1 if bad else 0)
PY
fi
case "${1:-}" in
  --toolkit) [[ $# -eq 3 ]] || usage; toolkit "$2" "$3"; return ;;
  --decompose) [[ $# -eq 3 ]] || usage; decompose "$2" "$3"; return ;;
  --board) [[ $# -eq 3 ]] || usage; board "$2" "$3"; return ;;
  --emit) [[ $# -ge 4 ]] || usage; shift; emit "$@"; return ;;
  --base-head) [[ $# -eq 6 ]] || usage; base_head "$2" "$3" "$4" "$5" "$6"; return ;;
  -*|"") usage ;;
esac
AT="$(realpath "$1")"; OUT="$2"; TS_SRC="${TS_SRC:?TS_SRC: TokenSpeed source checkout}"
TS_COMMIT="${TS_COMMIT:?TS_COMMIT: the TokenSpeed commit to require}"
mkdir -p "$OUT/argv" "$OUT/emit"
R="$AT/apps/inference_engine_benchmark/recipes"
export MODEL_PATH=/dummy/model DRAFT_MODEL_PATH=/dummy/draft SERVER_HOST=127.0.0.1 SERVER_PORT=30000
export GPU_IDS=0,1,2,3,4,5,6,7 TS_BIN=/dummy/ts
ds_records
for f in glm-5.3-flash/tokenspeed-mtp4-tp4ep1.sh glm-5.3-flash/tokenspeed-mtp4-tp8ep1.sh \
         glm-5.3-flash/tokenspeed-mtp4-tp8ep8.sh muse-spark-open/tokenspeed-mxfp4-moetp8ep1.sh \
         muse-spark-open/tokenspeed-mxfp4-tp8ep8.sh muse-spark-open/tokenspeed-mxfp4-dp8ep8-petit.sh \
         kimi-k3/tokenspeed-eagle3-tp8ep1.sh kimi-k3/tokenspeed-eagle3-tp8ep8.sh \
         kimi-k3/tokenspeed-eagle3-dp8ep8-petit.sh glm-5.3-flash/tokenspeed-mtp4-dp8ep8-petit.sh \
         kimi-k3/tokenspeed-eagle3-tp8ep8-petit.sh; do
  n="$(basename "$(dirname "$f")")-$(basename "$f" .sh)"
  rec "$n-default" "$f"
  rec "$n-envprint" "$f" RECIPE_PRINT_ARGV=1
  rec "$n-nogpu" "$f" -u GPU_IDS
  rec "$n-dist" "$f" DIST_INIT_ADDR=10.0.0.1:2000
  chunks="default 1024 2304 2368 2369 0 1k"
  # each Petit recipe's chunk bound and the value above it (refused); Kimi's default 8192 stated
  case "$f" in
    glm-5.3-flash/tokenspeed-mtp4-dp8ep8-petit.sh) chunks+=" 2464 2465" ;;
    kimi-k3/tokenspeed-eagle3-tp8ep8-petit.sh) chunks+=" 8192 10752 10753" ;;
  esac
  for chunk in $chunks; do
    rec "$n-chunk$chunk" "$f" RECIPE_PREFILL_CHUNK=$chunk
  done
  case "$f" in glm-5.3-flash/tokenspeed-mtp4-dp8ep8-petit.sh|kimi-k3/tokenspeed-eagle3-tp8ep8-petit.sh)
    # the shared-expert aux stream: off (default) and on accepted, any other value refused
    for aux in off on 1; do
      rec "$n-aux$aux" "$f" RECIPE_PETIT_SHARED_EXPERT_AUX_STREAM=$aux
    done ;;
  esac
  case "$f" in glm-5.3-flash/tokenspeed-mtp4-dp8ep8-petit.sh)
    # the tuned serving configurations: chunk 2304 with the aux stream
    for aux in off on; do
      rec "$n-chunk2304-aux$aux" "$f" RECIPE_PREFILL_CHUNK=2304 RECIPE_PETIT_SHARED_EXPERT_AUX_STREAM=$aux
    done ;;
  esac
  case "$f" in kimi-k3/tokenspeed-eagle3-tp8ep8-petit.sh)
    # the serving configurations: K3.1 Pro with a tokenizer copy, chunk 8192/10752 (10753 refused),
    # and the aux stream at chunk 10752
    for chunk in 8192 10752 10753; do
      rec "$n-ckk3.1-pro-tok-chunk$chunk" "$f" RECIPE_KIMI_CHECKPOINT=k3.1-pro TOKENIZER_PATH=/dummy/tokenizer RECIPE_PREFILL_CHUNK=$chunk
    done
    for aux in off on; do
      rec "$n-ckk3.1-pro-tok-chunk10752-aux$aux" "$f" RECIPE_KIMI_CHECKPOINT=k3.1-pro TOKENIZER_PATH=/dummy/tokenizer RECIPE_PREFILL_CHUNK=10752 RECIPE_PETIT_SHARED_EXPERT_AUX_STREAM=$aux
    done ;;
  esac
  case "$f" in glm-5.3-flash/tokenspeed-mtp4-tp8ep1.sh)
    # RECIPE_EXPERTS: fp8 (default) and mxfp4 accepted, any other value refused (a tree before
    # the variable ignores it: every value gives the default argv)
    for experts in fp8 mxfp4 bf16; do
      rec "$n-experts$experts" "$f" RECIPE_EXPERTS=$experts
    done ;;
  esac
  case "$f" in kimi-k3/*)
    for ck in k3 k3.1-pro k2; do
      rec "$n-ck$ck" "$f" RECIPE_KIMI_CHECKPOINT=$ck
      rec "$n-ck$ck-tok" "$f" RECIPE_KIMI_CHECKPOINT=$ck TOKENIZER_PATH=/dummy/tokenizer
    done ;;
  esac
done
# usage errors
bash -c "\"$R/glm-5.3-flash/tokenspeed-mtp4-tp8ep8.sh\" --bogus" >"$OUT/argv/usage-bogus.txt" 2>&1 || echo "rc=$?" >>"$OUT/argv/usage-bogus.txt"
unset MODEL_PATH DRAFT_MODEL_PATH SERVER_HOST SERVER_PORT GPU_IDS TS_BIN
# jobs are emitted at one path per tree (AT.jobs) so the emitted JSON's emitted_job is comparable
JOBS="$AT.jobs"; rm -rf "$JOBS"; mkdir -p "$JOBS"
declare -A MP=([deepseek-v4.1-flash]=/models/DeepSeek-V4.1-Flash-1017 [glm-5.3-flash]=/models/GLM-5.3-Flash
  [muse-spark-open]=/models/Muse-Spark-Open-816B-A42B-Quark-MXFP4
  [kimi-k3]=/models/hf/hub/models--moonshotai--Kimi-K3.1-Pro/snapshots/d9e99b0792a5e93b78ea9bea62a68167e36ddd9e)
for c in "$AT"/apps/inference_engine_benchmark/config/serving/*/*.json; do
  m="$(basename "$(dirname "$c")")"; b="$(basename "$c" .json)"
  extra=()
  [[ "$m" == kimi-k3 ]] && extra=(--server-env TOKENIZER_PATH=/dummy/tokenizer)
  # the four-GPU configurations' matrix clients read a token corpus
  grep -q '"prompt_source": *"random"' "$c" || extra+=(--token-corpus /dummy/token-corpus)
  # configurations with infx-agentic clients run InferenceX's runner from a checkout (--inferencex)
  ! grep -q '"kind": *"infx-agentic"' "$c" || extra+=(--inferencex /dummy/inferencex)
  rc=0
  python3 "$AT/skills/inference_engine/benchmark/scripts/manage_server.py" run --config "$c" \
    --emit-job "$JOBS/${m}__$b.job" --run-dir /dummy/run/$m/$b --model-path "${MP[$m]}" \
    --tokenspeed-source "$TS_SRC" --require-tokenspeed-commit "$TS_COMMIT" --require-clean-tokenspeed \
    --client-venv /dummy/venv "${extra[@]}" >"$OUT/emit/${m}__$b.out" 2>&1 || rc=$?
  echo "rc=$rc" >>"$OUT/emit/${m}__$b.out"
  [[ ! -f "$JOBS/${m}__$b.job" ]] || mv "$JOBS/${m}__$b.job" "$OUT/emit/"
done
# the start path: each configuration's recipe exec'ing an env-printing TS_BIN (one stub path per tree)
mkdir -p "$OUT/start" "$AT.stub"
STUB="$AT.stub/ts"
printf '#!/bin/sh\necho "argv: $*"\nenv | LC_ALL=C sort\n' >"$STUB"; chmod +x "$STUB"
INHERIT=(TOKENSPEED_PETIT_FUSE_PREP=1 TOKENSPEED_PETIT_STAGE1_N128=1 TOKENSPEED_PETIT_STAGE1_N128_SELECT=experts
  TOKENSPEED_PETIT_STAGE2_N128=1 TOKENSPEED_PETIT_FUSE_POST=1 TOKENSPEED_PETIT_STAGE1_N128_MAX_ROWS=64
  TOKENSPEED_PETIT_SHARED_EXPERT_AUX_STREAM=1 TOKENSPEED_DSV41_MONOKERNEL_MOE=1 TOKENSPEED_DSV41_MONOKERNEL_K2I=1
  TOKENSPEED_DSV41_MONOKERNEL_FUSED_ATTN=1)
for c in "$AT"/apps/inference_engine_benchmark/config/serving/*/*.json; do
  m="$(basename "$(dirname "$c")")"; b="$(basename "$c" .json)"; f="$OUT/start/${m}__$b.txt"
  mapfile -t cfg < <(python3 -c 'import json, sys
d = json.load(open(sys.argv[1]))
print(d.get("recipe") or "")
for k, v in sorted({**d.get("recipe_env", {}), **d.get("server_env", {})}.items()):
    print(f"{k}={v}")
for k in d.get("host_server_env", []):
    print(f"{k}=/dummy/{k.lower()}")' "$c")
  recipe="$R/$m/${cfg[0]:-}"  # a configuration without a TokenSpeed recipe gets no start record
  [[ -f "$recipe" && "${cfg[0]:-}" == tokenspeed-* ]] || continue
  start=(PATH=/usr/bin:/bin MODEL_PATH=/dummy/model DRAFT_MODEL_PATH=/dummy/draft SERVER_HOST=127.0.0.1
    SERVER_PORT=30000 GPU_IDS=0,1,2,3,4,5,6,7 TS_BIN="$STUB" "${cfg[@]:1}")
  : >"$f"
  for caller in clean inherited; do
    extra=(); [[ $caller == inherited ]] && extra=("${INHERIT[@]}")
    echo "=== $caller caller" >>"$f"
    rc=0; env -i "${start[@]}" "${extra[@]}" bash "$recipe" >>"$f" 2>/dev/null || rc=$?
    echo "rc=$rc" >>"$f"
  done
done
}
main "$@"; exit
