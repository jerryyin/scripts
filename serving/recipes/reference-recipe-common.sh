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
#                      only once the engine answers <engine>/health (srt-slurm's wait_for_workers_before_start).
#                      RECIPE_FRONTEND_ENV=(NAME=VALUE...) is the router's own environment (InferenceX `frontend.env`),
#                      exported into the router only; the word @RT_ROOTFS@ in a value becomes the image runtime's
#                      root at start (RT_ROOTFS from <ENGINE>_ENV_FILE; empty when unset, i.e. inside the image itself),
#                      so a file the image ships (e.g. an LD_PRELOAD library under /opt) is found in an unpacked
#                      runtime; an LD_PRELOAD that names a missing file is refused at start. Recorded as the
#                      record's frontend.env, with @RT_ROOTFS@ unresolved (absent when empty)
#   RECIPE_SERVICE=(argv...), RECIPE_SERVICE_ENV=(NAME=VALUE...), RECIPE_SERVICE_READY=REGEX,
#   RECIPE_SERVICE_TIMEOUT=S, RECIPE_SERVICE_LOG=FILE, RECIPE_SERVICE_PREAMBLE=DIR
#                      a sidecar (InferenceX `services: [{start: before_workers}]`) started first, with only
#                      its own environment added, its output in RECIPE_SERVICE_LOG; the engine starts once
#                      that log matches RECIPE_SERVICE_READY (within RECIPE_SERVICE_TIMEOUT s, default 1800);
#                      RECIPE_SERVICE_PREAMBLE is a directory created first (InferenceX `preamble: mkdir -p`);
#                      the word @ENGINE_PYTHON@ in RECIPE_SERVICE becomes the engine's Python at start
#   recipe_service_add NAME READY TIMEOUT PREAMBLE LOG -- NAME=VALUE... -- ARGV...
#                      one more sidecar (srt-slurm `services: [{start: before_workers}]`, several of them, e.g. ATOM's
#                      Mooncake master and owners), started after RECIPE_SERVICE in the order added, each once the one
#                      before it is ready, with only its own environment added (the NAME=VALUE words) and its output in
#                      LOG; READY is `log:REGEX` (LOG matches the extended regex, checked every 5 s: srt-slurm
#                      `readiness.log`) or `port:N` (a TCP connect to 127.0.0.1:N succeeds, checked every 1 s:
#                      `readiness.port`), within TIMEOUT s; PREAMBLE is shell run before the service's exec in the
#                      service's own shell (srt-slurm `preamble`, e.g. a ulimit), empty for none; the words
#                      @ENGINE_PYTHON@ and @RT_ROOTFS@ in ARGV become the engine's Python and the image runtime's root
#                      (empty inside the image itself) at start. Recorded as the record's "services" (absent when none)
#   RECIPE_FRONTEND_EXEC=1             RECIPE_FRONTEND is a command (its first word an executable on the runtime's
#                      PATH, e.g. ATOM's `atomesh launch`), not a `<python> -m` module; @ENGINE_PYTHON@ and @RT_ROOTFS@
#                      are resolved in its words at start. Recorded as frontend.exec (absent when 0)
#   RECIPE_VARIANT=(NAME=VALUE...)     opt-in deviations a layout records (e.g. a transport this host forces): each
#                      becomes a key of the record's variant and `,NAME=VALUE` of its variant_id (absent when empty)
#   RECIPE_RAISE_MEMLOCK=1             raise the soft RLIMIT_MEMLOCK to the hard limit before starting
#                      (InferenceX vllm-router.sh does this for the worker)
#   RECIPE_DATA_PARALLEL_SIZE=N        the attention data-parallel size recorded in the record's variant
# and recipe_log_detail may set
#   RECIPE_ENGINE_PYTHONPATH=DIR[:DIR]  put first on the engine's PYTHONPATH at start, before the one the runtime's
#                      env file sets (e.g. a sitecustomize.py hook directory, vLLM's RECIPE_STEP_RECORD); the engine
#                      process only, never the frontend or the service. Recorded as the record's "engine_pythonpath"
#                      (absent when empty)
# With a frontend or a service the recipe stays the process-group leader and supervises: SIGINT or SIGTERM
# (manage_server.py stop signals the whole group) is passed on as SIGTERM to every child it started, and when
# any child exits the others get SIGTERM and the recipe exits with that child's status.
#
# Environment (every reference recipe):
#   MODEL_PATH, SERVER_HOST, SERVER_PORT   required
#   GPU_IDS                                required to start (exported as HIP_VISIBLE_DEVICES)
#   RECIPE_CONC        1 (default) | a concurrency of the layout's override blocks
#   RECIPE_ENGINE_PORT the engine's own port behind a frontend (default SERVER_PORT + 1)
#   <ENGINE>_ENGINE_WRAP  off (default) | a command prefix (words split on blanks) put before the engine's Python
#                      for the engine process only, never the service or the frontend, e.g.
#                      VLLM_ENGINE_WRAP="<toolkit>/profiling/prof.sh trace" with PROF_TRACE_OUT (and PROF_TRACE_EXTRA)
#                      for a rocprofv3 kernel trace of the engine and its ranks behind a router; logged as
#                      "recipe: engine wrap: ..." on stderr at start; absent from --print-argv and the record
#   RECIPE_STATE_DIR   off (default: every engine state and cache where the runtime's env and the engines put
#                      them: HOME is the caller's (the toolkit's runtime.env leaves it, naming the image's home
#                      RT_HOME=<runtime>/rootfs/root; an older one exports HOME there, so the runtime is written),
#                      and aiter writes its JIT modules and FlyDSL cache into its package directory when that is
#                      writable) | an absolute directory: after sourcing <ENGINE>_ENV_FILE the recipe
#                      puts every engine state and cache below it (RECIPE_STATE_ENV: HOME, XDG_CACHE_HOME,
#                      XDG_CONFIG_HOME, CARGO_HOME, CCACHE_DIR, AITER_JIT_DIR, FLYDSL_RUNTIME_CACHE_DIR,
#                      TRITON_CACHE_DIR, AMD_COMGR_CACHE_DIR, TORCHINDUCTOR_CACHE_DIR, TORCH_EXTENSIONS_DIR,
#                      VLLM_CACHE_ROOT, VLLM_CONFIG_ROOT), so the runtime is only read; the first start seeds
#                      it from the runtime (recipe_state_seed) and later starts reuse it. Recorded as the
#                      record's "state" (absent when off); TMPDIR stays the caller's (UMBP's socket path)
#   (include shim)     on the start path, when the image runtime's rootfs (RT_ROOTFS) has multiarch Python headers
#                      (usr/include/<multiarch>/python3.X/pyconfig.h, which its usr/include/python3.X/pyconfig.h
#                      includes as <multiarch/python3.X/pyconfig.h>) that no CPATH entry provides, the recipe links
#                      each into an include shim (RECIPE_STATE_DIR/include-shim, else a new directory below
#                      ${TMPDIR:-/tmp}) and puts it first on CPATH, so the image's gcc, which searches the host's
#                      /usr/include, compiles a Python extension (Triton's launcher, hip_utils.c) for the image's
#                      Python; the runtime is only read. Logged as "recipe: include shim: ..." on stderr; absent
#                      from --print-argv and the record
#   --print-argv       print the server argv (one per line) and the recipe environment, then one JSON line
#                      (the record): {"schema_version":1,"engine","layout","variant":{"conc",
#                      "synthetic_acceptance","data_parallel_size"[,"log_detail"]},"variant_id","recipe",
#                      "recipe_sha256","common","common_sha256","argv","env","engine_port","metrics_url",
#                      "frontend":{"argv","pythonpath","wait_for_engine","port"[,"env"][,"exec"]}|null,"service":{"argv","env",
#                      "ready","log"}|null[,"services":[{"name","argv","env","ready","timeout","preamble","log"}]],
#                      "raise_memlock"[,"state":{"dir","env","seed"}]}; start nothing

RECIPE_ARGV=()
RECIPE_ENV=()
RECIPE_FRONTEND=()
RECIPE_FRONTEND_PYTHONPATH=""
RECIPE_FRONTEND_WAIT=0
RECIPE_FRONTEND_ENV=()
RECIPE_SERVICE=()
RECIPE_SERVICE_ENV=()
RECIPE_SERVICE_READY=""
RECIPE_SERVICE_TIMEOUT=1800
RECIPE_SERVICE_LOG=""
RECIPE_SERVICE_PREAMBLE=""
RECIPE_RAISE_MEMLOCK=0
RECIPE_DATA_PARALLEL_SIZE=1
RECIPE_ENGINE_PYTHONPATH=""
RECIPE_FRONTEND_EXEC=0
RECIPE_VARIANT=()
# recipe_service_add's services: names in start order; per index i the arrays RECIPE_SVC_ENV_i and RECIPE_SVC_ARGV_i.
RECIPE_SERVICES=()
RECIPE_SVC_READY=()
RECIPE_SVC_TIMEOUT=()
RECIPE_SVC_PREAMBLE=()
RECIPE_SVC_LOG=()

# recipe_service_add NAME READY TIMEOUT PREAMBLE LOG -- NAME=VALUE... -- ARGV...: one more sidecar (see the header).
recipe_service_add() {
  local name=$1 ready=$2 timeout=$3 preamble=$4 log=$5 i=${#RECIPE_SERVICES[@]}
  shift 5
  [[ ${1:-} == -- ]] || { echo "recipe_service_add $name: -- NAME=VALUE... -- ARGV..." >&2; exit 2; }
  shift
  [[ $ready =~ ^(log:.+|port:[0-9]+)$ ]] || { echo "recipe_service_add $name: READY is log:REGEX or port:N: $ready" >&2; exit 2; }
  [[ $timeout =~ ^[1-9][0-9]*$ ]] || { echo "recipe_service_add $name: TIMEOUT is seconds: $timeout" >&2; exit 2; }
  local env=()
  while (($#)) && [[ $1 != -- ]]; do env+=("$1"); shift; done
  [[ ${1:-} == -- ]] || { echo "recipe_service_add $name: -- NAME=VALUE... -- ARGV..." >&2; exit 2; }
  shift
  (($#)) || { echo "recipe_service_add $name: no ARGV" >&2; exit 2; }
  RECIPE_SERVICES+=("$name")
  RECIPE_SVC_READY+=("$ready")
  RECIPE_SVC_TIMEOUT+=("$timeout")
  RECIPE_SVC_PREAMBLE+=("$preamble")
  RECIPE_SVC_LOG+=("$log")
  declare -g -a "RECIPE_SVC_ENV_$i=()" "RECIPE_SVC_ARGV_$i=()"
  local -n env_ref="RECIPE_SVC_ENV_$i" argv_ref="RECIPE_SVC_ARGV_$i"
  env_ref=("${env[@]}")
  argv_ref=("$@")
}

# recipe_service_words: the counted words of every recipe_service_add service, for recipe_record.
recipe_service_words() {
  local i
  RECIPE_SERVICE_WORDS=("${#RECIPE_SERVICES[@]}")
  for ((i = 0; i < ${#RECIPE_SERVICES[@]}; i++)); do
    local -n env_ref="RECIPE_SVC_ENV_$i" argv_ref="RECIPE_SVC_ARGV_$i"
    RECIPE_SERVICE_WORDS+=("${RECIPE_SERVICES[i]}" "${RECIPE_SVC_READY[i]}" "${RECIPE_SVC_TIMEOUT[i]}"
      "${RECIPE_SVC_PREAMBLE[i]}" "${RECIPE_SVC_LOG[i]}" "${#env_ref[@]}" "${env_ref[@]}" "${#argv_ref[@]}" "${argv_ref[@]}")
  done
}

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

# recipe_state_env: RECIPE_STATE_ENV, the variables RECIPE_STATE_DIR (an absolute directory, not /) sets after
# the runtime's env is sourced: every engine state and cache the engines and the runtime env write below it.
recipe_state_env() {
  local s=${RECIPE_STATE_DIR%/}
  [[ ${RECIPE_STATE_DIR} == /* && -n $s ]] || {
    echo "RECIPE_STATE_DIR must be off or an absolute directory other than /: ${RECIPE_STATE_DIR}" >&2; exit 2; }
  RECIPE_STATE_ENV=(
    "HOME=$s/home" "XDG_CACHE_HOME=$s/home/.cache" "XDG_CONFIG_HOME=$s/home/.config"
    "CARGO_HOME=$s/cargo" "CCACHE_DIR=$s/ccache"
    "AITER_JIT_DIR=$s/aiter-jit" "FLYDSL_RUNTIME_CACHE_DIR=$s/flydsl-cache"
    "TRITON_CACHE_DIR=$s/triton" "AMD_COMGR_CACHE_DIR=$s/comgr" "TORCHINDUCTOR_CACHE_DIR=$s/torchinductor"
    "TORCH_EXTENSIONS_DIR=$s/torch-extensions" "VLLM_CACHE_ROOT=$s/vllm-cache" "VLLM_CONFIG_ROOT=$s/vllm-config"
  )
}

# What recipe_state_seed copies (the record's state.seed); the source is only read.
RECIPE_STATE_SEED_HOME_EXCLUDES=(./.cargo ./.rustup ./go ./.cache/ccache ./.cache/pip ./.cache/sglang/rust_extensions/targets)
RECIPE_STATE_SEED_JIT_EXCLUDES=(./build ./__pycache__ ./flydsl_cache)

# recipe_state_seed PYTHON: on the first start with this RECIPE_STATE_DIR (no seed marker), copy what the engines
# need from the runtime into it, reading the runtime only: the runtime's HOME (runtime.env's RT_HOME, or the HOME an
# older runtime.env exports, when it lies in RT_ROOTFS) without its toolchains and build trees (RECIPE_STATE_SEED_HOME_EXCLUDES) into HOME, e.g. SGLang's
# built Rust extensions and JIT kernels (~/.cache/sglang), tvm-ffi's addon, tilelang's kernels; and aiter's
# prebuilt JIT modules (the package's jit directory, found by PYTHON without importing aiter, less
# RECIPE_STATE_SEED_JIT_EXCLUDES) into AITER_JIT_DIR, which aiter then imports them from, and its FlyDSL cache
# into FLYDSL_RUNTIME_CACHE_DIR. The runtime's rustup toolchains stay where they are (RUSTUP_HOME, read: SGLang's
# Rust-extension loader fingerprints `cargo --version` and `rustc -vV`). Then export RECIPE_STATE_ENV.
recipe_state_seed() {
  local python=$1 rt_home=${RT_HOME:-$HOME} s=${RECIPE_STATE_DIR%/} jit kv dirs=() ex=()
  for kv in "${RECIPE_STATE_ENV[@]}"; do dirs+=("${kv#*=}"); done
  mkdir -p "${dirs[@]}"
  if [[ -n ${RT_ROOTFS:-} && $rt_home == "${RT_ROOTFS%/}"/* && -d $rt_home ]]; then
    if [[ ! -e $s/home/.recipe-state-seed ]]; then
      for kv in "${RECIPE_STATE_SEED_HOME_EXCLUDES[@]}"; do ex+=("--exclude=$kv"); done
      tar -C "$rt_home" "${ex[@]}" -cf - . | tar -C "$s/home" -xf -
      echo "$rt_home" > "$s/home/.recipe-state-seed"
      echo "recipe: state: seeded $s/home from $rt_home" >&2
    fi
    if [[ -d $rt_home/.rustup ]]; then export RUSTUP_HOME="$rt_home/.rustup"; fi
  fi
  jit=$("$python" -c 'import importlib.util as u, os; s = u.find_spec("aiter")
print(os.path.join(os.path.dirname(s.origin), "jit") if s and s.origin else "")' 2>/dev/null) || jit=""
  if [[ -n $jit && -d $jit && ! -e $s/aiter-jit/.recipe-state-seed ]]; then
    ex=()
    for kv in "${RECIPE_STATE_SEED_JIT_EXCLUDES[@]}"; do ex+=("--exclude=$kv"); done
    tar -C "$jit" "${ex[@]}" -cf - . | tar -C "$s/aiter-jit" -xf -
    if [[ -d $jit/flydsl_cache ]]; then tar -C "$jit/flydsl_cache" -cf - . | tar -C "$s/flydsl-cache" -xf -; fi
    echo "$jit" > "$s/aiter-jit/.recipe-state-seed"
    echo "recipe: state: seeded $s/aiter-jit and $s/flydsl-cache from $jit" >&2
  fi
  export "${RECIPE_STATE_ENV[@]}"
  echo "recipe: state: ${RECIPE_STATE_ENV[*]}${RUSTUP_HOME:+ RUSTUP_HOME=$RUSTUP_HOME}" >&2
}

# recipe_include_shim DIR: the include shim (header): link RT_ROOTFS's usr/include/<multiarch>/python3.X directories that
# no CPATH entry provides into DIR and put DIR first on CPATH; nothing without RT_ROOTFS or such a directory.
recipe_include_shim() {
  local dir=$1 root inc rel entry found need=() entries=()
  [[ -n ${RT_ROOTFS:-} ]] || return 0
  root=${RT_ROOTFS%/}
  IFS=: read -r -a entries <<< "${CPATH:-}"
  for inc in "$root"/usr/include/*/python3*/pyconfig.h; do
    [[ -f $inc ]] || continue
    rel=${inc#"$root/usr/include/"}
    rel=${rel%/pyconfig.h}
    found=0
    for entry in "${entries[@]}"; do
      if [[ -n $entry && -f $entry/$rel/pyconfig.h ]]; then found=1; fi
    done
    ((found)) || need+=("$rel")
  done
  ((${#need[@]})) || return 0
  for rel in "${need[@]}"; do
    mkdir -p "$dir/${rel%/*}"
    ln -sfn "$root/usr/include/$rel" "$dir/$rel"
  done
  export CPATH="$dir${CPATH:+:$CPATH}"
  echo "recipe: include shim: CPATH=$CPATH (${need[*]} -> $root/usr/include)" >&2
}

# recipe_frontend_endpoints: the router arguments srt-slurm owns (StaticRouterFrontend.build_router_command):
# the one worker URL, then the router's host and port.
recipe_frontend_endpoints() {
  RECIPE_FRONTEND+=(--worker-urls "http://${SERVER_HOST}:${RECIPE_ENGINE_PORT_RESOLVED}"
    --host "${SERVER_HOST}" --port "${SERVER_PORT}")
}

# recipe_record SCRIPT: the --print-argv JSON line (python3 encodes it; arrays are passed as counted lists).
recipe_record() {
  local script=$1 common=$2 layout engine
  engine=$(tr '[:upper:]' '[:lower:]' <<< "${RECIPE_ENGINE}")
  layout=$(basename "$script" .sh)
  layout=${layout#*-*-}
  local state=""
  if [[ -n ${RECIPE_STATE_DIR:-} ]]; then state=$(printf '%s\n' "${RECIPE_STATE_DIR%/}" "${RECIPE_STATE_ENV[@]}"); fi
  recipe_service_words
  RECIPE_LOG_DETAIL_RESOLVED=${RECIPE_LOG_DETAIL_RESOLVED:-} RECIPE_STATE_RESOLVED=$state \
    RECIPE_ENGINE_PYTHONPATH_RESOLVED=${RECIPE_ENGINE_PYTHONPATH} RECIPE_FRONTEND_EXEC_RESOLVED=${RECIPE_FRONTEND_EXEC} \
    RECIPE_VARIANT_RESOLVED="$(((${#RECIPE_VARIANT[@]})) && printf '%s\n' "${RECIPE_VARIANT[@]}")" \
    RECIPE_STATE_SEED_RESOLVED="${RECIPE_STATE_SEED_HOME_EXCLUDES[*]}|${RECIPE_STATE_SEED_JIT_EXCLUDES[*]}" python3 - "$engine" "$layout" "$script" "$common" "${RECIPE_CONC:-1}" "${RECIPE_SYNTHETIC_ACCEPTANCE:-off}" \
    "${RECIPE_DATA_PARALLEL_SIZE}" "${RECIPE_ENGINE_PORT_RESOLVED}" \
    "http://${SERVER_HOST}:${RECIPE_ENGINE_PORT_RESOLVED}/metrics" "${SERVER_PORT}" "${RECIPE_FRONTEND_PYTHONPATH}" \
    "${RECIPE_FRONTEND_WAIT}" "${RECIPE_SERVICE_READY}" "${RECIPE_SERVICE_LOG}" "${RECIPE_RAISE_MEMLOCK}" \
    "${#RECIPE_ARGV[@]}" "${RECIPE_ARGV[@]}" "${#RECIPE_ENV[@]}" "${RECIPE_ENV[@]}" \
    "${#RECIPE_FRONTEND[@]}" "${RECIPE_FRONTEND[@]}" "${#RECIPE_SERVICE[@]}" "${RECIPE_SERVICE[@]}" \
    "${#RECIPE_SERVICE_ENV[@]}" "${RECIPE_SERVICE_ENV[@]}" "${#RECIPE_FRONTEND_ENV[@]}" "${RECIPE_FRONTEND_ENV[@]}" \
    "${RECIPE_SERVICE_WORDS[@]}" <<'PY'
import hashlib, json, os, sys
a = sys.argv[1:]
(engine, layout, script, common, conc, acceptance, dp, engine_port, metrics_url, server_port, fpath, fwait,
 ready, slog, memlock) = a[:15]
rest = a[15:]
def take():
    global rest
    n = int(rest[0]); out = rest[1:1 + n]; rest = rest[1 + n:]; return out
argv, env, frontend, service, service_env, frontend_env = take(), take(), take(), take(), take(), take()
services = []
for _ in range(int(rest.pop(0))):  # recipe_service_add's services, in start order
    name, ready, timeout, preamble, log = rest[:5]
    rest = rest[5:]
    services.append({"name": name, "argv": None, "env": None, "ready": ready, "timeout": int(timeout),
                     "preamble": preamble, "log": log})
    services[-1]["env"] = dict(item.split("=", 1) for item in take())
    services[-1]["argv"] = take()
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
pairs = lambda items: dict(item.split("=", 1) for item in items)
variant = {"conc": conc, "synthetic_acceptance": acceptance, "data_parallel_size": int(dp)}
log_detail = os.environ.get("RECIPE_LOG_DETAIL_RESOLVED")
if log_detail:  # an opt-in logging variant (recipe_log_detail); absent from the published recipe's record
    variant["log_detail"] = log_detail
deviations = [line.split("=", 1) for line in os.environ.get("RECIPE_VARIANT_RESOLVED", "").splitlines() if line]
variant.update(deviations)  # RECIPE_VARIANT: opt-in deviations; absent from the published recipe's record
record = {
    "schema_version": 1, "engine": engine, "layout": layout, "variant": variant,
    "variant_id": f"conc={conc},al={acceptance}" + (f",log={log_detail}" if log_detail else "")
    + "".join(f",{k}={v}" for k, v in deviations), "recipe": script, "recipe_sha256": sha(script),
    "common": common, "common_sha256": sha(common), "argv": argv, "env": pairs(env),
    "engine_port": int(engine_port), "metrics_url": metrics_url,
    "frontend": {"argv": frontend, "pythonpath": fpath or None, "wait_for_engine": fwait == "1",
                 "port": int(server_port)} if frontend else None,
    "service": {"argv": service, "env": pairs(service_env), "ready": ready, "log": slog} if service else None,
    "raise_memlock": memlock == "1",
}
if services:  # recipe_service_add's sidecars; absent when a layout has none
    record = {**{k: v for k, v in record.items() if k != "raise_memlock"}, "services": services,
              "raise_memlock": record["raise_memlock"]}
if frontend and frontend_env:  # the router's own environment (RECIPE_FRONTEND_ENV); absent when it has none
    record["frontend"]["env"] = pairs(frontend_env)
if frontend and os.environ.get("RECIPE_FRONTEND_EXEC_RESOLVED") == "1":  # a command, not `<python> -m`
    record["frontend"]["exec"] = True
engine_pythonpath = os.environ.get("RECIPE_ENGINE_PYTHONPATH_RESOLVED")
if engine_pythonpath:  # an opt-in hook directory (recipe_log_detail); absent from the published recipe's record
    record["engine_pythonpath"] = engine_pythonpath.split(":")
state = os.environ.get("RECIPE_STATE_RESOLVED")
if state:  # the opt-in RECIPE_STATE_DIR (recipe_state_env); absent from the published recipe's record
    lines = state.splitlines()
    home_ex, jit_ex = (x.split() for x in os.environ["RECIPE_STATE_SEED_RESOLVED"].split("|"))
    record["state"] = {"dir": lines[0], "env": pairs(lines[1:]), "seed": {
        "home": {"from": "the runtime's HOME (runtime.env), when in RT_ROOTFS", "exclude": home_ex},
        "aiter_jit": {"from": "the aiter package's jit directory (the engine's Python)", "exclude": jit_ex},
        "flydsl_cache": {"from": "the aiter package's jit/flydsl_cache"},
        "rustup_home": "the runtime HOME's .rustup, read in place", "when": "no .recipe-state-seed marker yet"}}
print(json.dumps(record, separators=(",", ":")))
PY
}

# recipe_service_start PYTHON I: start recipe_service_add's service I as a child of the supervisor (pids, stop_children
# are recipe_supervise's) and wait until it is ready; a service that exits or is not ready in time stops the others.
recipe_service_start() {
  local python=$1 i=$2 root=${RT_ROOTFS:-} word argv=() name=${RECIPE_SERVICES[$2]} ready=${RECIPE_SVC_READY[$2]}
  local timeout=${RECIPE_SVC_TIMEOUT[$2]} log=${RECIPE_SVC_LOG[$2]} preamble=${RECIPE_SVC_PREAMBLE[$2]} waited=0 pid
  local -n env_ref="RECIPE_SVC_ENV_$i" argv_ref="RECIPE_SVC_ARGV_$i"
  for word in "${argv_ref[@]}"; do word=${word//@ENGINE_PYTHON@/$python}; argv+=("${word//@RT_ROOTFS@/${root%/}}"); done
  mkdir -p "$(dirname "$log")"
  echo "recipe: service $name: ${env_ref[*]:+${env_ref[*]} }${preamble:+[$preamble] }${argv[*]} (log $log)" >&2
  env "${env_ref[@]}" bash -c "${preamble:+$preamble}"$'\n''exec "$@"' "$name" "${argv[@]}" > "$log" 2>&1 &
  pid=$!
  pids+=("$pid")
  while :; do
    if [[ $ready == log:* ]]; then
      grep -Eq "${ready#log:}" "$log" 2>/dev/null && break
    elif (exec 3<> "/dev/tcp/127.0.0.1/${ready#port:}") 2>/dev/null; then
      break
    fi
    kill -0 "$pid" 2>/dev/null || { echo "recipe: service $name exited before ready" >&2; tail -n 20 "$log" >&2; stop_children; wait; exit 1; }
    ((waited < timeout)) || { echo "recipe: service $name not ready in ${timeout} s" >&2; tail -n 20 "$log" >&2; stop_children; wait; exit 1; }
    if [[ $ready == log:* ]]; then sleep 5; waited=$((waited + 5)); else sleep 1; waited=$((waited + 1)); fi
  done
  echo "recipe: service $name ready after ${waited} s" >&2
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
  # The router's own environment (RECIPE_FRONTEND_ENV), resolved and checked before anything starts.
  local frontend_env=() kv root=${RT_ROOTFS:-}
  for kv in "${RECIPE_FRONTEND_ENV[@]}"; do frontend_env+=("${kv//@RT_ROOTFS@/${root%/}}"); done
  for kv in "${frontend_env[@]}"; do
    if [[ ${kv%%=*} == LD_PRELOAD && ! -f ${kv#*=} ]]; then
      echo "recipe: frontend LD_PRELOAD names no file: ${kv#*=}" >&2; exit 1
    fi
  done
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
  local i
  for ((i = 0; i < ${#RECIPE_SERVICES[@]}; i++)); do
    recipe_service_start "$python" "$i"
  done
  ( export "${RECIPE_ENV[@]}"; exec "${RECIPE_ENGINE_WRAP_ARGV[@]}" "$python" "${RECIPE_ARGV[@]}" ) &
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
    local frontend=() fword
    if [[ ${RECIPE_FRONTEND_EXEC} == 1 ]]; then
      for fword in "${RECIPE_FRONTEND[@]}"; do fword=${fword//@ENGINE_PYTHON@/$python}; frontend+=("${fword//@RT_ROOTFS@/${root%/}}"); done
    else
      frontend=("$python" -m "${RECIPE_FRONTEND[@]}")
    fi
    echo "recipe: frontend: ${frontend_env[*]:+${frontend_env[*]} }${frontend[*]}" >&2
    ( [[ -z ${RECIPE_FRONTEND_PYTHONPATH} ]] || export PYTHONPATH="${RECIPE_FRONTEND_PYTHONPATH}${PYTHONPATH:+:$PYTHONPATH}"
      ((${#frontend_env[@]} == 0)) || export "${frontend_env[@]}"
      exec "${frontend[@]}" ) &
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
  RECIPE_STATE_ENV=()
  if [[ -n ${RECIPE_STATE_DIR:-} ]]; then
    recipe_state_env
  fi
  local common layout
  common=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")
  layout=$(cd "$(dirname "$script")" && pwd)/$(basename "$script")
  if [[ ${1:-} == --print-argv ]]; then
    printf '%s\n' "${RECIPE_ARGV[@]}"
    printf 'env %s\n' "${RECIPE_ENV[@]}"
    recipe_record "$layout" "$common"
    return 0
  fi
  [[ $# -eq 0 ]] || { echo "usage: $script [--print-argv]" >&2; exit 2; }
  : "${GPU_IDS:?Set GPU_IDS to the admitted physical GPU set}"
  # The record goes to the server log before the runtime's environment (its PATH) is in place.
  echo "recipe-resolved $(recipe_record "$layout" "$common")" >&2
  local env_file=${RECIPE_ENGINE}_ENV_FILE python_var=${RECIPE_ENGINE}_PYTHON
  if [[ -n ${!env_file:-} ]]; then
    # shellcheck source=/dev/null
    source "${!env_file}"
  fi
  local python=${!python_var:-${RT_PYTHON:-}}
  [[ -n $python ]] || { echo "Set ${python_var} or ${env_file}" >&2; exit 2; }
  local wrap_var=${RECIPE_ENGINE}_ENGINE_WRAP
  RECIPE_ENGINE_WRAP_ARGV=()
  if [[ -n ${!wrap_var:-} ]]; then
    read -r -a RECIPE_ENGINE_WRAP_ARGV <<< "${!wrap_var}"
    echo "recipe: engine wrap: ${RECIPE_ENGINE_WRAP_ARGV[*]}" >&2
  fi
  if [[ -n ${RECIPE_STATE_DIR:-} ]]; then
    recipe_state_seed "$python"
    recipe_include_shim "${RECIPE_STATE_DIR%/}/include-shim"
  elif [[ -n ${RT_ROOTFS:-} ]] && compgen -G "${RT_ROOTFS%/}/usr/include/*/python3*/pyconfig.h" > /dev/null; then
    recipe_include_shim "$(mktemp -d "${TMPDIR:-/tmp}/recipe-include-shim.XXXXXX")"
  fi
  export HIP_VISIBLE_DEVICES="${GPU_IDS}"
  if [[ -n ${RECIPE_ENGINE_PYTHONPATH} ]]; then
    RECIPE_ENV+=("PYTHONPATH=${RECIPE_ENGINE_PYTHONPATH}${PYTHONPATH:+:$PYTHONPATH}")
    echo "recipe: engine PYTHONPATH: ${RECIPE_ENGINE_PYTHONPATH}${PYTHONPATH:+:$PYTHONPATH}" >&2
  fi
  if [[ ${RECIPE_RAISE_MEMLOCK} == 1 ]]; then
    ulimit -S -l "$(ulimit -H -l)"
  fi
  if ((${#RECIPE_FRONTEND[@]} + ${#RECIPE_SERVICE[@]} + ${#RECIPE_SERVICES[@]})); then
    recipe_supervise "$python"
  fi
  export "${RECIPE_ENV[@]}"
  exec "${RECIPE_ENGINE_WRAP_ARGV[@]}" "$python" "${RECIPE_ARGV[@]}"
}
