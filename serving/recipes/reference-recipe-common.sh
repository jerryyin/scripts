# shellcheck shell=bash
# The part every reference-engine recipe shares (InferenceX's recipes for SGLang and vLLM, one
# <engine>-<method>-common.sh per engine and model, one <engine>-<method>-<layout>.sh per layout).
# A port of lightseekorg/amd-tracking apps/inference_engine_benchmark/recipes/reference-recipe-common.sh at
# 312e8f3099daeebd3105280acee3369d1f104b16 (a layout without a frontend or service prints and starts what that
# file's does) with the --print-argv record line manage_server.py run --config reads, and the layouts InferenceX
# serves behind a router (srt-slurm `frontend`) with a sidecar service started before the engine (srt-slurm
# `services`, e.g. vLLM's UMBP KV-offload server).
#
# Sourced by the engine's common file, which then sets
#   RECIPE_MODEL_NAME  the model named in the MODEL_PATH refusal ("Set MODEL_PATH to the <name> checkpoint")
#   RECIPE_ENGINE      the prefix of the engine's start variables: <ENGINE>_ENV_FILE (the image runtime's
#                      runtime.env from prepare_runtime.py --kind image, sourced first; it sets RT_PYTHON
#                      and the image's environment) and <ENGINE>_PYTHON (default: $RT_PYTHON); lowercased it
#                      is the record's "engine" (vllm, sglang)
#   RECIPE_PORT_FLAG   the engine's HTTP port flag, given its port after --host SERVER_HOST
# and defines recipe_base_argv (RECIPE_ARGV and RECIPE_ENV of the base role) and
# recipe_synthetic_acceptance (RECIPE_SYNTHETIC_ACCEPTANCE's flags or environment, after the layout's
# overrides), and may define recipe_log_detail (an opt-in logging variant for the server-log breakdown,
# tokenspeed/serving/e2e_decompose.py --engine; off by default, so the published recipe is unchanged; it sets
# RECIPE_LOG_DETAIL_RESOLVED, recorded as the variant's "log_detail"). A layout script defines recipe_conc_overrides CONC and calls recipe_main "${BASH_SOURCE[0]}" "$@".
# recipe_conc_overrides may also set
#   RECIPE_FRONTEND=(module args...)  a router started as `<python> -m module args...` in front of the engine
#                      (InferenceX `frontend: {type: vllm-router | sglang-router}`): the router serves
#                      SERVER_PORT and the engine moves to RECIPE_ENGINE_PORT (default SERVER_PORT + 1).
#                      recipe_frontend_endpoints appends the srt-slurm-owned router arguments (worker URL,
#                      host, port). RECIPE_FRONTEND_PYTHONPATH is put first on the router's PYTHONPATH (a
#                      router installed with pip --target, e.g. vllm-router), RECIPE_FRONTEND_WAIT=1 starts it
#                      only once the engine answers <engine>/health (srt-slurm's wait_for_workers_before_start)
#   RECIPE_SERVICE=(argv...), RECIPE_SERVICE_ENV=(NAME=VALUE...), RECIPE_SERVICE_READY=REGEX,
#   RECIPE_SERVICE_TIMEOUT=S, RECIPE_SERVICE_LOG=FILE, RECIPE_SERVICE_PREAMBLE=DIR
#                      a sidecar (InferenceX `services: [{start: before_workers}]`) started first, with only
#                      its own environment added, its output in RECIPE_SERVICE_LOG; the engine starts once
#                      that log matches RECIPE_SERVICE_READY (within RECIPE_SERVICE_TIMEOUT s, default 1800);
#                      RECIPE_SERVICE_PREAMBLE is a directory created first (InferenceX `preamble: mkdir -p`);
#                      the word @ENGINE_PYTHON@ in RECIPE_SERVICE becomes the engine's Python at start
#   RECIPE_RAISE_MEMLOCK=1             raise the soft RLIMIT_MEMLOCK to the hard limit before starting
#                      (InferenceX vllm-router.sh does this for the worker)
#   RECIPE_DATA_PARALLEL_SIZE=N        the attention data-parallel size recorded in the record's variant
# With a frontend or a service the recipe stays the process-group leader and supervises: SIGINT or SIGTERM
# (manage_server.py stop signals the whole group) is passed on as SIGTERM to every child it started, and when
# any child exits the others get SIGTERM and the recipe exits with that child's status.
#
# Environment (every reference recipe):
#   MODEL_PATH, SERVER_HOST, SERVER_PORT   required
#   GPU_IDS                                required to start (exported as HIP_VISIBLE_DEVICES)
#   RECIPE_CONC        1 (default) | a concurrency of the layout's override blocks
#   RECIPE_ENGINE_PORT the engine's own port behind a frontend (default SERVER_PORT + 1)
#   --print-argv       print the server argv (one per line) and the recipe environment, then one JSON line
#                      (the record): {"schema_version":1,"engine","layout","variant":{"conc",
#                      "synthetic_acceptance","data_parallel_size"[,"log_detail"]},"variant_id","recipe",
#                      "recipe_sha256","common","common_sha256","argv","env","engine_port","metrics_url",
#                      "frontend":{"argv","pythonpath","wait_for_engine","port"}|null,"service":{"argv","env",
#                      "ready","log"}|null,"raise_memlock"}; start nothing

RECIPE_ARGV=()
RECIPE_ENV=()
RECIPE_FRONTEND=()
RECIPE_FRONTEND_PYTHONPATH=""
RECIPE_FRONTEND_WAIT=0
RECIPE_SERVICE=()
RECIPE_SERVICE_ENV=()
RECIPE_SERVICE_READY=""
RECIPE_SERVICE_TIMEOUT=1800
RECIPE_SERVICE_LOG=""
RECIPE_SERVICE_PREAMBLE=""
RECIPE_RAISE_MEMLOCK=0
RECIPE_DATA_PARALLEL_SIZE=1

# recipe_set FLAG VALUE: replace FLAG's value, or append FLAG VALUE (an override block's key).
recipe_set() {
  local flag=$1 value=$2 i
  for ((i = 0; i < ${#RECIPE_ARGV[@]}; i++)); do
    if [[ ${RECIPE_ARGV[i]} == "$flag" ]]; then
      RECIPE_ARGV[i + 1]=$value
      return
    fi
  done
  RECIPE_ARGV+=("$flag" "$value")
}

# recipe_flag FLAG: append the valueless FLAG unless present (an override block's `key: true`).
recipe_flag() {
  local flag=$1 word
  for word in "${RECIPE_ARGV[@]}"; do [[ $word == "$flag" ]] && return; done
  RECIPE_ARGV+=("$flag")
}

# recipe_drop FLAG: remove the valueless FLAG (an override block's `key: null` for a boolean key).
recipe_drop() {
  local flag=$1 word kept=()
  for word in "${RECIPE_ARGV[@]}"; do [[ $word == "$flag" ]] || kept+=("$word"); done
  RECIPE_ARGV=("${kept[@]}")
}

# recipe_env_set NAME=VALUE: replace NAME's value in RECIPE_ENV, or append it (an override block's env).
recipe_env_set() {
  local name=${1%%=*} i
  for ((i = 0; i < ${#RECIPE_ENV[@]}; i++)); do
    if [[ ${RECIPE_ENV[i]%%=*} == "$name" ]]; then
      RECIPE_ENV[i]=$1
      return
    fi
  done
  RECIPE_ENV+=("$1")
}

# recipe_check_count NAME VALUE: refuse a logging variant that is not a positive integer.
recipe_check_count() {
  [[ $2 =~ ^[1-9][0-9]*$ ]] || { echo "$1 must be off or a positive integer: $2" >&2; exit 2; }
}

# recipe_check_acceptance AL: refuse an RECIPE_SYNTHETIC_ACCEPTANCE that is not a number (off is the caller's).
recipe_check_acceptance() {
  [[ $1 =~ ^[0-9]+(\.[0-9]+)?$ ]] || { echo "RECIPE_SYNTHETIC_ACCEPTANCE must be off or a number: $1" >&2; exit 2; }
}

# recipe_frontend_endpoints: the router arguments srt-slurm owns (StaticRouterFrontend.build_router_command):
# the one worker URL, then the router's host and port.
recipe_frontend_endpoints() {
  RECIPE_FRONTEND+=(--worker-urls "http://${SERVER_HOST}:${RECIPE_ENGINE_PORT_RESOLVED}"
    --host "${SERVER_HOST}" --port "${SERVER_PORT}")
}

# recipe_record SCRIPT: the --print-argv JSON line (python3 encodes it; arrays are passed as counted lists).
recipe_record() {
  local script=$1 common=$2 layout engine metrics_port
  engine=$(tr '[:upper:]' '[:lower:]' <<< "${RECIPE_ENGINE}")
  layout=$(basename "$script" .sh)
  layout=${layout#*-*-}
  metrics_port=${RECIPE_ENGINE_PORT_RESOLVED}
  RECIPE_LOG_DETAIL_RESOLVED=${RECIPE_LOG_DETAIL_RESOLVED:-} python3 - "$engine" "$layout" "$script" "$common" "${RECIPE_CONC:-1}" "${RECIPE_SYNTHETIC_ACCEPTANCE:-off}" \
    "${RECIPE_DATA_PARALLEL_SIZE}" "${RECIPE_ENGINE_PORT_RESOLVED}" \
    "http://${SERVER_HOST}:${metrics_port}/metrics" "${SERVER_PORT}" "${RECIPE_FRONTEND_PYTHONPATH}" \
    "${RECIPE_FRONTEND_WAIT}" "${RECIPE_SERVICE_READY}" "${RECIPE_SERVICE_LOG}" "${RECIPE_RAISE_MEMLOCK}" \
    "${#RECIPE_ARGV[@]}" "${RECIPE_ARGV[@]}" "${#RECIPE_ENV[@]}" "${RECIPE_ENV[@]}" \
    "${#RECIPE_FRONTEND[@]}" "${RECIPE_FRONTEND[@]}" "${#RECIPE_SERVICE[@]}" "${RECIPE_SERVICE[@]}" \
    "${#RECIPE_SERVICE_ENV[@]}" "${RECIPE_SERVICE_ENV[@]}" <<'PY'
import hashlib, json, os, sys
a = sys.argv[1:]
(engine, layout, script, common, conc, acceptance, dp, engine_port, metrics_url, server_port, fpath, fwait,
 ready, slog, memlock) = a[:15]
rest = a[15:]
def take():
    global rest
    n = int(rest[0]); out = rest[1:1 + n]; rest = rest[1 + n:]; return out
argv, env, frontend, service, service_env = take(), take(), take(), take(), take()
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
pairs = lambda items: dict(item.split("=", 1) for item in items)
variant = {"conc": conc, "synthetic_acceptance": acceptance, "data_parallel_size": int(dp)}
log_detail = os.environ.get("RECIPE_LOG_DETAIL_RESOLVED")
if log_detail:  # an opt-in logging variant (recipe_log_detail); absent from the published recipe's record
    variant["log_detail"] = log_detail
print(json.dumps({
    "schema_version": 1, "engine": engine, "layout": layout, "variant": variant,
    "variant_id": f"conc={conc},al={acceptance}" + (f",log={log_detail}" if log_detail else ""), "recipe": script, "recipe_sha256": sha(script),
    "common": common, "common_sha256": sha(common), "argv": argv, "env": pairs(env),
    "engine_port": int(engine_port), "metrics_url": metrics_url,
    "frontend": {"argv": frontend, "pythonpath": fpath or None, "wait_for_engine": fwait == "1",
                 "port": int(server_port)} if frontend else None,
    "service": {"argv": service, "env": pairs(service_env), "ready": ready, "log": slog} if service else None,
    "raise_memlock": memlock == "1",
}, separators=(",", ":")))
PY
}

# recipe_supervise PYTHON: start the service, the engine and the frontend as children of this process (the
# process-group leader manage_server.py started) and supervise them (see the header).
recipe_supervise() {
  local python=$1 pids=() pid rc=0 waited=0 engine_pid
  stop_children() {
    trap '' INT TERM
    local p
    for p in "${pids[@]}"; do kill -TERM "$p" 2>/dev/null || true; done
  }
  trap 'echo "recipe: signal: SIGTERM to children ${pids[*]}" >&2; stop_children; wait; exit 143' INT TERM
  if ((${#RECIPE_SERVICE[@]})); then
    local service=() word
    for word in "${RECIPE_SERVICE[@]}"; do service+=("${word//@ENGINE_PYTHON@/$python}"); done
    [[ -z ${RECIPE_SERVICE_PREAMBLE} ]] || mkdir -p "${RECIPE_SERVICE_PREAMBLE}"
    echo "recipe: service: ${service[*]} (log ${RECIPE_SERVICE_LOG})" >&2
    env "${RECIPE_SERVICE_ENV[@]}" "${service[@]}" > "${RECIPE_SERVICE_LOG}" 2>&1 &
    pids+=($!)
    until grep -Eq "${RECIPE_SERVICE_READY}" "${RECIPE_SERVICE_LOG}" 2>/dev/null; do
      kill -0 "${pids[0]}" 2>/dev/null || { echo "recipe: service exited before ready" >&2; tail -n 20 "${RECIPE_SERVICE_LOG}" >&2; stop_children; exit 1; }
      ((waited < RECIPE_SERVICE_TIMEOUT)) || { echo "recipe: service not ready in ${RECIPE_SERVICE_TIMEOUT} s" >&2; stop_children; exit 1; }
      sleep 5; waited=$((waited + 5))
    done
    echo "recipe: service ready after ${waited} s" >&2
  fi
  ( export "${RECIPE_ENV[@]}"; exec "$python" "${RECIPE_ARGV[@]}" ) &
  engine_pid=$!
  pids+=("$engine_pid")
  if ((${#RECIPE_FRONTEND[@]})); then
    if [[ ${RECIPE_FRONTEND_WAIT} == 1 ]]; then
      until curl -sf -o /dev/null --max-time 5 "http://${SERVER_HOST}:${RECIPE_ENGINE_PORT_RESOLVED}/health"; do
        kill -0 "$engine_pid" 2>/dev/null || { echo "recipe: engine exited before healthy" >&2; stop_children; wait; exit 1; }
        sleep 5
      done
      echo "recipe: engine healthy; starting the frontend" >&2
    fi
    echo "recipe: frontend: $python -m ${RECIPE_FRONTEND[*]}" >&2
    ( [[ -z ${RECIPE_FRONTEND_PYTHONPATH} ]] || export PYTHONPATH="${RECIPE_FRONTEND_PYTHONPATH}${PYTHONPATH:+:$PYTHONPATH}"
      exec "$python" -m "${RECIPE_FRONTEND[@]}" ) &
    pids+=($!)
  fi
  wait -n "${pids[@]}" || rc=$?
  echo "recipe: a child exited (status $rc); SIGTERM to the others" >&2
  stop_children
  wait || true
  exit "$rc"
}

recipe_main() {
  local script=$1
  shift
  : "${MODEL_PATH:?Set MODEL_PATH to the ${RECIPE_MODEL_NAME} checkpoint}"
  : "${SERVER_HOST:?Set SERVER_HOST explicitly}"
  : "${SERVER_PORT:?Set SERVER_PORT explicitly}"
  RECIPE_ENGINE_PORT_RESOLVED=${SERVER_PORT}
  recipe_base_argv
  recipe_conc_overrides "${RECIPE_CONC:-1}"
  recipe_synthetic_acceptance
  RECIPE_LOG_DETAIL_RESOLVED=""
  if declare -F recipe_log_detail > /dev/null; then
    recipe_log_detail
  fi
  if ((${#RECIPE_FRONTEND[@]})); then
    RECIPE_ENGINE_PORT_RESOLVED=${RECIPE_ENGINE_PORT:-$((SERVER_PORT + 1))}
    recipe_frontend_endpoints
  fi
  RECIPE_ARGV+=(--host "${SERVER_HOST}" "${RECIPE_PORT_FLAG}" "${RECIPE_ENGINE_PORT_RESOLVED}")
  local common
  common=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")
  if [[ ${1:-} == --print-argv ]]; then
    printf '%s\n' "${RECIPE_ARGV[@]}"
    printf 'env %s\n' "${RECIPE_ENV[@]}"
    recipe_record "$(cd "$(dirname "$script")" && pwd)/$(basename "$script")" "$common"
    return 0
  fi
  [[ $# -eq 0 ]] || { echo "usage: $script [--print-argv]" >&2; exit 2; }
  : "${GPU_IDS:?Set GPU_IDS to the admitted physical GPU set}"
  # The record goes to the server log before the runtime's environment (its PATH) is in place.
  echo "recipe-resolved $(recipe_record "$(cd "$(dirname "$script")" && pwd)/$(basename "$script")" "$common")" >&2
  local env_file=${RECIPE_ENGINE}_ENV_FILE python_var=${RECIPE_ENGINE}_PYTHON
  if [[ -n ${!env_file:-} ]]; then
    # shellcheck source=/dev/null
    source "${!env_file}"
  fi
  local python=${!python_var:-${RT_PYTHON:-}}
  [[ -n $python ]] || { echo "Set ${python_var} or ${env_file}" >&2; exit 2; }
  export HIP_VISIBLE_DEVICES="${GPU_IDS}"
  if [[ ${RECIPE_RAISE_MEMLOCK} == 1 ]]; then
    ulimit -S -l "$(ulimit -H -l)"
  fi
  if ((${#RECIPE_FRONTEND[@]} + ${#RECIPE_SERVICE[@]})); then
    recipe_supervise "$python"
  fi
  export "${RECIPE_ENV[@]}"
  exec "$python" "${RECIPE_ARGV[@]}"
}
