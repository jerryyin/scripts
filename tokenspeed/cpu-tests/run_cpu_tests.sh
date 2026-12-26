#!/usr/bin/env bash
# run_cpu_tests.sh TREE SWITCH_SET [SWITCH_SET...]
# Run TokenSpeed's Gluon Petit owner tests that need no GPU on one source tree (a checkout or a
# `git archive` export), once per switch set, under board/no-gpu/no-gpu-run (every /dev/kfd and
# /dev/dri open refused and logged), with TokenSpeed's platform taken from its owner fixture
# `mi350_platform` (tokenspeed-kernel/test/conftest.py) and Triton's active driver a stub that answers
# target queries (gfx950) without a device (cpu_standin.py), in the pytest process (mi350_platform_plugin.py)
# and in every Python child it starts (sitecustomize.py, with CPU_TESTS_PLATFORM_STANDIN=1).
# A switch set is one argument of space-separated VAR=VALUE pairs; "OFF" is the empty set
# (the minimal run: run_cpu_tests.sh TREE OFF).
# Per set it runs tokenspeed-kernel/test/amd/ops/moe/test_gluon_petit.py and
# test_gluon_petit_variants.py, then test/runtime/test_gluon_petit_backend.py; once (switches off)
# test/runtime/test_deepseek_v4_config.py; prints one summary line each and exits 1 if any failed. A file of the
# default set that TREE does not have is skipped and named "(absent, skipped: FILE)" on its line. The stand-in also
# answers two device queries with no device (cpu_standin.py): ServerArgs' GPU memory (MI355X, 288 GiB;
# CPU_TESTS_GPU_MEMORY_MIB) and torch.cuda.is_current_stream_capturing (False).
# Extra pytest arguments for the kernel set: CPU_TESTS_KERNEL_ARGS. Timeout per pytest: CPU_TESTS_TIMEOUT (900 s).
# CPU_TESTS_ONLY="PATH[::NODE] ..." (TREE-relative, whitespace- or newline-separated, never globbed; a word starting
# with "-" is a pytest option for every pytest) runs only those instead of the sets above, each once per
# switch set: the tokenspeed-kernel/ ones in one pytest from tokenspeed-kernel (as the kernel set runs),
# the others in one from TREE; one line per set and directory. A named file not in TREE exits 2 first.
# A pytest option that takes a value is written OPT=VALUE in CPU_TESTS_ONLY (--deselect=PATH::NODE, -k=WORD), since a
# space would split it. CPU_TESTS_SELECT="EXPR" passes -k "EXPR" to every pytest, spaces included ('e4m3 or
# prefill_fp8'), as tests-job.sh --select does on a GPU.
# CPU_TESTS_PER_FILE=1 (with CPU_TESTS_ONLY) runs each named path in its own pytest instead: one line per set and
# path, so each file's counts come from one invocation (a consolidation proof's per-file counts).
# With --collect-only among the options the line lists each collected node ID on its own line, then the
# count (no extra -q: a second -q makes pytest print per-file counts instead of IDs).
# A pytest that ends with status 5 ("no tests ran") because every file it ran skipped itself at module level counts
# as passed, its line ending "(no tests ran)"; status 5 with nothing collected or everything deselected fails.
# CPU_TESTS_LOG=DIR writes each pytest's whole output (failure tracebacks included) to DIR/<set dir args>.log (a name
# over 200 characters is cut to 150 and a hash of the whole, so each pytest keeps its own log).
# CPU_TESTS_PYTHONPATH=DIR[:DIR...] puts those directories on PYTHONPATH after this directory and before the tree's, so a
# compiled package built from TREE outside the system Python (e.g. `pip install --target DIR ./tokenspeed-scheduler`)
# shadows the installed one; relative entries are made absolute, and a missing directory exits 2 first.
# CPU_TESTS_SCRIPT="PATH [ARG...]" (TREE-relative PATH, whitespace- or newline-separated, never globbed) instead runs
# `python3 PATH ARG...` once per switch set, from PATH's directory (so a test file's sibling imports resolve),
# in the same environment (no-gpu-run, the stand-in, the set's variables), its output passed through and a last
# line "[SET] PATH ARG...: exit N": a test file's script modes, e.g. test_deepseek_v41_attn_compile.py
# --mono-isa DIR. A relative ARG naming an existing path in the caller's directory is made absolute.
# CPU_TESTS_MODULE="MODULE [ARG...]" (whitespace- or newline-separated, never globbed) instead runs
# `python3 -m MODULE ARG...` once per switch set, from TREE, in the same environment (the module importable from
# TREE's Python directories on PYTHONPATH, or CPU_TESTS_PYTHONPATH's), its output passed through and a last line
# "[SET] -m MODULE ARG...: exit N": a package's command-line mode, e.g. tokenspeed_kernel.regions MODULE:TABLE
# --probes (a region table's boundary probes as JSON lines). A relative ARG naming an existing path in the caller's
# directory is made absolute.
# CPU_TESTS_CARGO="ARG..." instead runs `cargo test ARG...` from TREE/tokenspeed-engine once per switch set, in the same
# environment (no-gpu-run, the stand-in for the Python the engine's tests embed, the set's variables, CPU_TESTS_PYTHONPATH),
# printing each test binary's Running and "test result" lines and its failing tests, then a last line
# "[SET] cargo test ARG...: P passed, F failed, I ignored in B test binaries: exit N" (CPU_TESTS_LOG keeps the whole output;
# CPU_TESTS_TIMEOUT covers the build too). TREE without tokenspeed-engine/Cargo.toml exits 2.
# CPU_TESTS_CPP="BUILD [GTEST_ARG...]" instead configures TREE/tokenspeed-scheduler into BUILD (CMake, Ninja, Release,
# TOKENSPEED_SCHEDULER_BUILD_TESTS=ON, TOKENSPEED_SCHEDULER_BUILD_PYTHON=OFF, FetchContent under BUILD/_deps; the
# tokenspeed-spdlog CMake finds is the one on PYTHONPATH, so CPU_TESTS_PYTHONPATH can pin the tree's), builds
# tokenspeed_scheduler_tests with CPU_TESTS_JOBS (4) jobs, then runs it once per switch set under no-gpu-run with
# GTEST_ARG..., printing gtest's summary lines and a last line
# "[SET] tokenspeed_scheduler_tests ARG...: P passed, F failed, S skipped of N: exit N" (CPU_TESTS_LOG keeps the build's
# and each run's whole output). A failed configure or build prints its last 20 lines and exits 1; TREE without
# tokenspeed-scheduler/CMakeLists.txt exits 2. The scheduler's C++ tests need no Python or device.
# CPU_TESTS_ASM_DIR=DIR writes each compile's AMDGCN listing under DIR (mi350_platform_plugin.py); with
# more than one switch set, each set's under DIR/<set> (the set with every character outside
# [A-Za-z0-9_.=-] replaced by '_', e.g. DIR/OFF, DIR/TOKENSPEED_X=1), so the sets' listings stay apart.
# A TokenSpeed file registered for GPU CI (`register_cuda_ci`) may hold cases that allocate on the device: here they
# fail with "No CUDA GPUs are available" at every tree (test/runtime/test_device_handle.py: 11 of 109 at 4bd8be75, the
# same 11 of 121 on main-based trees, where its test_device_rejects_storage_commands_before_submitting_any_work and
# test_rust_host.py's test_the_data_plane_leaves_a_plans_storage_operations_to_the_host also fail, with AttributeError
# 'host_store_hold_max_plans', while the installed compiled engine is older than the tree: an install mismatch;
# tokenspeed-kernel/test/benchmark/test_benchmark_dsa_generator.py::test_full_glm53_profile_runs_sparse_attention_cores_only
# at 2e9b2d76 and 5eb31db6), or with "tokenspeed-kernel requires an NVIDIA CUDA, AMD ROCm, or Ascend NPU device"
# where a dispatch asks the platform (tokenspeed-kernel/test/test_selection.py::TestGemmDispatchProfiling's two tests
# at every tree: r5-decgemm), which is no regression. Deselect those nodes (`--deselect PATH::NODE` in
# CPU_TESTS_ONLY) or run the file on a GPU.
# The gfx950 GPU test files (tokenspeed-kernel/test/amd/gfx950/**) are collected and fail here: their module-level
# `if not is_cdna4(): pytest.skip(...)` (or `pytestmark = pytest.mark.skipif(not is_cdna4(), ...)`) does not skip,
# since the stand-in answers gfx950, and their cases launch on the device (test_eplb_dispatch_gfx950.py: 27 failed).
# Name no whole file of them in CPU_TESTS_ONLY; run them as a GPU job. A node of one that only compiles or evaluates
# Python (the *_compiles_without_spills tests, route-rule tests) runs here when named as PATH::NODE (r2-port-index:
# 19 such nodes of five gfx950 files passed, with CPU_TESTS_ASM_DIR listings).
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
NO_GPU=$HERE/../../board/no-gpu/no-gpu-run
[[ $# -ge 2 ]] || { awk 'NR > 1 && /^set -euo pipefail/ { exit } NR > 1' "$0" >&2; exit 2; }
TREE=$(cd "$1" && pwd); shift
ASM_BASE=${CPU_TESTS_ASM_DIR:-}
NSETS=$#
asm_dir() {  # SWITCHES: the set's listing directory when several sets share CPU_TESTS_ASM_DIR
  if [[ -n $ASM_BASE ]] && (( NSETS > 1 )); then
    export CPU_TESTS_ASM_DIR=$ASM_BASE/$(printf '%s' "$1" | tr -c 'A-Za-z0-9_.=-' '_')
  fi
}
export PYTHONDONTWRITEBYTECODE=1
EXTRA_PATH=""
if [[ -n ${CPU_TESTS_PYTHONPATH:-} ]]; then
  IFS=: read -r -a extra <<<"$CPU_TESTS_PYTHONPATH"
  for d in "${extra[@]}"; do
    [[ -n $d ]] || continue
    [[ -d $d ]] || { echo "run_cpu_tests.sh: CPU_TESTS_PYTHONPATH: $d is not a directory" >&2; exit 2; }
    EXTRA_PATH+=$(cd "$d" && pwd):
  done
fi
export PYTHONPATH=$HERE:$EXTRA_PATH$TREE/tokenspeed-kernel/python:$TREE/tokenspeed-kernel-amd/python:$TREE/python
export TS_KERNEL_TEST=$TREE/tokenspeed-kernel/test
export CPU_TESTS_PLATFORM_STANDIN=1  # sitecustomize.py: the stand-in in child processes too
T=${CPU_TESTS_TIMEOUT:-900}
status=0
# a pytest summary line holds one of tests-job.sh's outcomes (xfailed or xpassed alone included); a count of
# warnings never stands alone in one, so it is not an alternative here
summary() { grep -E "^FAILED|^ERROR|[0-9]+ (subtests? )?(passed|failed|errors?|skipped|deselected|xfailed|xpassed|rerun)|no tests ran" | sed 's/ - .*//' | tr '\n' ' '; }
# --collect-only: one collected node ID a line (pytest -q prints them), then its count or errors
collected() { grep -E '^[^ ]+::[^ ]|[0-9]+ tests? collected|^ERROR|[0-9]+ errors?' | awk '!seen[$0]++'; }
# pytest's status 5 ("no tests ran") is success where its last summary line counts skipped tests and nothing else:
# every named file skipped itself at module level (pytest.skip(allow_module_level=True), e.g. a file that needs a
# CDNA4 GPU); with none collected or every test deselected it stays a failure
only_skipped() {  # PYTEST-OUTPUT
  local last
  last=$(printf '%s\n' "$1" | grep -E "[0-9]+ (subtests? )?(passed|failed|errors?|skipped|deselected|xfailed|xpassed|rerun)" | tail -1)
  [[ $last =~ [0-9]+\ skipped ]] && ! [[ $last =~ (passed|failed|error|deselected|xfailed|xpassed|rerun) ]]
}
log_name() {  # TEXT: a CPU_TESTS_LOG file name, the text with every character outside [A-Za-z0-9_.=-] made '_'; one over
  # 200 characters keeps its first 150 and a hash of the whole, so two logs whose names differ only past the cut stay
  # apart (a long switch set's per-file logs overwrote each other when the name was cut at 200: r2c-woa-fix)
  local name
  name=$(printf '%s' "$1" | tr -c 'A-Za-z0-9_.=-' '_')
  if (( ${#name} > 200 )); then name=${name:0:150}-$(printf '%s' "$name" | sha256sum | cut -c1-16); fi
  printf '%s' "$name"
}
run() {  # DIR SWITCHES PYTEST-ARGS...
  local dir=$1 sw=$2; shift 2
  local out rc=0 filter=summary
  case " $* " in *" --collect-only "*) filter=collected ;; esac
  # shellcheck disable=SC2086
  local select=()
  [[ -z ${CPU_TESTS_SELECT:-} ]] || select=(-k "$CPU_TESTS_SELECT")
  out=$(cd "$dir" && env ${sw/#OFF/} timeout "$T" "$NO_GPU" -- python3 -m pytest -q -p no:cacheprovider \
        -p mi350_platform_plugin -rf "${select[@]}" "$@" 2>&1) || rc=$?
  if [[ -n ${CPU_TESTS_LOG:-} ]]; then  # the whole pytest output, which the one-line summary cuts to its counts
    mkdir -p "$CPU_TESTS_LOG"
    printf '%s\n' "$out" > "$CPU_TESTS_LOG/$(log_name "$sw ${dir#"$TREE"} $*").log"
  fi
  printf '%s\n' "$out" | $filter
  if (( rc == 5 )) && [[ $filter == summary ]] && only_skipped "$out"; then printf '(no tests ran) '; rc=0; fi
  return $rc
}
if [[ -n ${CPU_TESTS_CPP:-} ]]; then
  read -r -d '' -a cpp <<<"$CPU_TESTS_CPP" || true  # every line's words, never globbed
  (( ${#cpp[@]} )) || { echo "run_cpu_tests.sh: CPU_TESTS_CPP names no build directory" >&2; exit 2; }
  [[ -f $TREE/tokenspeed-scheduler/CMakeLists.txt ]] ||
    { echo "run_cpu_tests.sh: CPU_TESTS_CPP: $TREE has no tokenspeed-scheduler/CMakeLists.txt" >&2; exit 2; }
  mkdir -p "${cpp[0]}"
  build=$(cd "${cpp[0]}" && pwd) gargs=("${cpp[@]:1}") rc=0
  out=$(cmake -S "$TREE/tokenspeed-scheduler" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
          -DTOKENSPEED_SCHEDULER_BUILD_TESTS=ON -DTOKENSPEED_SCHEDULER_BUILD_PYTHON=OFF \
          -DFETCHCONTENT_BASE_DIR="$build/_deps" 2>&1 &&
        cmake --build "$build" --target tokenspeed_scheduler_tests -j "${CPU_TESTS_JOBS:-4}" 2>&1) || rc=$?
  if [[ -n ${CPU_TESTS_LOG:-} ]]; then mkdir -p "$CPU_TESTS_LOG"; printf '%s\n' "$out" > "$CPU_TESTS_LOG/cpp_build.log"; fi
  if (( rc )); then
    printf '%s\n' "$out" | tail -20
    echo "run_cpu_tests.sh: CPU_TESTS_CPP: configuring or building tokenspeed_scheduler_tests in $build failed (exit $rc)"
    exit 1
  fi
  for sw in "$@"; do
    rc=0
    # shellcheck disable=SC2086
    out=$(cd "$build" && env ${sw/#OFF/} timeout "$T" "$NO_GPU" -- ./tokenspeed_scheduler_tests "${gargs[@]}" 2>&1) || rc=$?
    if [[ -n ${CPU_TESTS_LOG:-} ]]; then
      printf '%s\n' "$out" > "$CPU_TESTS_LOG/$(log_name "$sw cpp ${gargs[*]}").log"
    fi
    printf '%s\n' "$out" | grep -E '^\[==========\] [0-9]+ tests? from .* ran\.|^\[  (PASSED  |SKIPPED |FAILED  )\] ' | awk '!seen[$0]++' || true
    totals=$(printf '%s\n' "$out" | awk '
      /^\[==========\] [0-9]+ tests? from .* ran\./ { n = $2 }
      /^\[  PASSED  \] [0-9]+ tests?/ { p = $4 }
      /^\[  SKIPPED \] [0-9]+ tests?,/ { s = $4 }
      /^\[  FAILED  \] [0-9]+ tests?,/ { f = $4 }
      END { printf "%d passed, %d failed, %d skipped of %d", p, f, s, n }')
    echo "[$sw] tokenspeed_scheduler_tests${gargs[*]:+ ${gargs[*]}}: $totals: exit $rc"
    (( rc )) && status=1
  done
  exit $status
fi
if [[ -n ${CPU_TESTS_CARGO:-} ]]; then
  read -r -d '' -a cargs <<<"$CPU_TESTS_CARGO" || true  # every line's words, never globbed
  [[ -f $TREE/tokenspeed-engine/Cargo.toml ]] ||
    { echo "run_cpu_tests.sh: CPU_TESTS_CARGO: $TREE has no tokenspeed-engine/Cargo.toml" >&2; exit 2; }
  for sw in "$@"; do
    rc=0
    # shellcheck disable=SC2086
    out=$(cd "$TREE/tokenspeed-engine" && env ${sw/#OFF/} timeout "$T" "$NO_GPU" -- cargo test "${cargs[@]}" 2>&1) || rc=$?
    if [[ -n ${CPU_TESTS_LOG:-} ]]; then
      mkdir -p "$CPU_TESTS_LOG"
      printf '%s\n' "$out" > "$CPU_TESTS_LOG/$(log_name "$sw cargo test ${cargs[*]}").log"
    fi
    printf '%s\n' "$out" | grep -E '^ +Running |^test result: |^test .* FAILED$|^error' || true
    totals=$(printf '%s\n' "$out" | awk '/^test result: /{ n++; for (i = 1; i < NF; i++) {
        if ($(i + 1) ~ /^passed/) p += $i; if ($(i + 1) ~ /^failed/) f += $i; if ($(i + 1) ~ /^ignored/) g += $i } }
      END { printf "%d passed, %d failed, %d ignored in %d test binaries", p, f, g, n }')
    echo "[$sw] cargo test ${cargs[*]}: $totals: exit $rc"
    (( rc )) && status=1
  done
  exit $status
fi
if [[ -n ${CPU_TESTS_SCRIPT:-} ]]; then
  read -r -d '' -a words <<<"$CPU_TESTS_SCRIPT" || true  # every line's words, never globbed
  path=${words[0]}
  [[ -f $TREE/$path ]] || { echo "run_cpu_tests.sh: CPU_TESTS_SCRIPT: $path not in $TREE" >&2; exit 2; }
  args=()
  for a in "${words[@]:1}"; do
    if [[ $a != /* && -e $a ]]; then args+=("$(cd "$(dirname "$a")" && pwd)/$(basename "$a")"); else args+=("$a"); fi
  done
  for sw in "$@"; do
    asm_dir "$sw"
    rc=0
    # shellcheck disable=SC2086
    (cd "$(dirname "$TREE/$path")" && env ${sw/#OFF/} timeout "$T" "$NO_GPU" -- python3 "$TREE/$path" "${args[@]}") || rc=$?
    echo "[$sw] $path ${args[*]}: exit $rc"
    (( rc )) && status=1
  done
  exit $status
fi
if [[ -n ${CPU_TESTS_MODULE:-} ]]; then
  read -r -d '' -a words <<<"$CPU_TESTS_MODULE" || true  # every line's words, never globbed
  (( ${#words[@]} )) || { echo "run_cpu_tests.sh: CPU_TESTS_MODULE names no module" >&2; exit 2; }
  module=${words[0]}
  args=()
  for a in "${words[@]:1}"; do
    if [[ $a != /* && -e $a ]]; then args+=("$(cd "$(dirname "$a")" && pwd)/$(basename "$a")"); else args+=("$a"); fi
  done
  for sw in "$@"; do
    asm_dir "$sw"
    rc=0
    # shellcheck disable=SC2086
    (cd "$TREE" && env ${sw/#OFF/} timeout "$T" "$NO_GPU" -- python3 -m "$module" "${args[@]}") || rc=$?
    echo "[$sw] -m $module ${args[*]}: exit $rc"
    (( rc )) && status=1
  done
  exit $status
fi
if [[ -n ${CPU_TESTS_ONLY:-} ]]; then
  # read splits without globbing (node IDs keep their [params]); -d '' reads every line, not the first only
  read -r -d '' -a words <<<"$CPU_TESTS_ONLY" || true
  opts=() kern=() top=()
  for w in "${words[@]}"; do
    case $w in
      -*) opts+=("$w") ;;
      *) [[ -e $TREE/${w%%::*} ]] || { echo "run_cpu_tests.sh: CPU_TESTS_ONLY: ${w%%::*} not in $TREE" >&2; exit 2; }
         if [[ $w == tokenspeed-kernel/* ]]; then kern+=("$w"); else top+=("$w"); fi ;;
    esac
  done
  (( ${#kern[@]} + ${#top[@]} )) || { echo "run_cpu_tests.sh: CPU_TESTS_ONLY names no test path" >&2; exit 2; }
  only() {  # SWITCHES DIR PATH... (paths TREE-relative)
    local sw=$1 dir=$2 o rc=0; shift 2
    o=$(run "$TREE/$dir" "$sw" "${opts[@]}" "${@#"$dir"}") || rc=$?
    if (( rc )); then echo "[$sw] $*: $o(exit $rc)"; else echo "[$sw] $*: $o"; fi
    return $rc
  }
  case ${CPU_TESTS_PER_FILE:-0} in 0 | 1) ;; *) echo "run_cpu_tests.sh: CPU_TESTS_PER_FILE: 0 or 1" >&2; exit 2 ;; esac
  for sw in "$@"; do
    asm_dir "$sw"
    if [[ ${CPU_TESTS_PER_FILE:-0} == 1 ]]; then
      for w in "${kern[@]}"; do only "$sw" tokenspeed-kernel/ "$w" || status=1; done
      for w in "${top[@]}"; do only "$sw" "" "$w" || status=1; done
      continue
    fi
    if (( ${#kern[@]} )); then only "$sw" tokenspeed-kernel/ "${kern[@]}" || status=1; fi
    if (( ${#top[@]} )); then only "$sw" "" "${top[@]}" || status=1; fi
  done
  exit $status
fi
# the default set's files present in TREE (DIR-relative), and a note naming the absent ones (an older or other
# tree, e.g. one without test_gluon_petit_variants.py): an absent file is skipped, not a pytest error
present() {  # DIR FILE... -> PRESENT=(...) ABSENT_NOTE
  local dir=$1 f; shift; PRESENT=() ABSENT_NOTE=""
  for f in "$@"; do
    if [[ -f $dir/$f ]]; then PRESENT+=("$f"); else ABSENT_NOTE+="${ABSENT_NOTE:+, }$f"; fi
  done
  [[ -z $ABSENT_NOTE ]] || ABSENT_NOTE="(absent, skipped: $ABSENT_NOTE) "
}
for sw in "$@"; do
  asm_dir "$sw"
  present "$TREE/tokenspeed-kernel" test/amd/ops/moe/test_gluon_petit.py test/amd/ops/moe/test_gluon_petit_variants.py
  k="$ABSENT_NOTE"
  if (( ${#PRESENT[@]} )); then
    # shellcheck disable=SC2086
    k+=$(run "$TREE/tokenspeed-kernel" "$sw" "${PRESENT[@]}" ${CPU_TESTS_KERNEL_ARGS:-}) || status=1
  fi
  present "$TREE" test/runtime/test_gluon_petit_backend.py
  b="$ABSENT_NOTE"
  if (( ${#PRESENT[@]} )); then b+=$(run "$TREE" "$sw" "${PRESENT[@]}") || status=1; fi
  echo "[$sw] kernel CPU set: $k| backend: $b"
done
asm_dir OFF
present "$TREE" test/runtime/test_deepseek_v4_config.py
c="$ABSENT_NOTE"
if (( ${#PRESENT[@]} )); then c+=$(run "$TREE" OFF "${PRESENT[@]}") || status=1; fi
echo "[OFF] test_deepseek_v4_config.py: $c"
exit $status
