#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

show_usage() {
  echo "Usage:"
  echo "  $0 trace <command> [args...]   # Run rocprofv3 kernel trace"
  echo "  $0 att <command> [args...]     # Run rocprofv3 ATT profiling"
  echo "  $0 windows 'D:T:1 G:T:N ...' [SCALE]  # Print a --collection-period value, one triplet per window"
  exit 1
}

# Resolve the ROCm root WITHOUT mutating the filesystem, supporting both layouts:
#   - normal ROCm image:   /opt/rocm  (or a versioned /opt/rocm-*)
#   - therock image:       ROCm lives in the venv as _rocm_sdk_devel, NO /opt/rocm
#   - unpacked image runtime (no /opt/rocm on the host): $ROCM_PATH when it holds bin/rocprofv3
# Sets global ROCM_DIR. rocprofv3 ATT does NOT need /opt/rocm to exist as long as
# --preload / --att-library-path / LD_LIBRARY_PATH point at the right lib dir, so we
# never create a symlink here (forcing /opt/rocm in base setup is too invasive).
resolve_rocm_dir() {
  if [[ -e /opt/rocm ]]; then
    ROCM_DIR=$(readlink -f /opt/rocm)
  else
    local versioned venv
    versioned=$(ls -d /opt/rocm-* 2>/dev/null | head -1)
    venv=$(ls -d /opt/venv/lib/python*/site-packages/_rocm_sdk_devel 2>/dev/null | head -1)
    if [[ -n "$versioned" ]]; then
      ROCM_DIR=$(readlink -f "$versioned")
    elif [[ -n "${ROCM_PATH:-}" && -x "${ROCM_PATH}/bin/rocprofv3" ]]; then
      ROCM_DIR=$(readlink -f "$ROCM_PATH")   # an unpacked image runtime's ROCm (prepare_runtime.py --kind image)
    elif [[ -n "$venv" ]]; then
      ROCM_DIR="$venv"   # therock layout
    elif venv=$(python3 -c 'from rocm_sdk_core._cli import _get_module_path; print(_get_module_path(True))' 2>/dev/null) \
        && [[ -d "$venv" ]]; then
      ROCM_DIR="$venv"   # pip rocm-sdk wheels (rocm_sdk_core/_rocm_sdk_devel in site-packages)
    else
      echo "Error: no ROCm found (/opt/rocm, /opt/rocm-*, venv _rocm_sdk_devel or the rocm_sdk_core package)"
      return 1
    fi
  fi
  echo "[ROCm] using ROCM_DIR=$ROCM_DIR"
}

# Set up environment for the profiler / IREE with HIP.
setup_hip_env() {
  # IREE_HIP_DYLIB_PATH tells IREE where to find libamdhip64.so
  export IREE_HIP_DYLIB_PATH="$ROCM_DIR/lib"
  # Also add to LD_LIBRARY_PATH for the profiler and the trace decoder
  export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:$ROCM_DIR/lib"
}

trace() {
  local OUTBASE="rocprof_ktrace"
  if [[ ${PROF_TRACE_PAIRED:-0} != 0 ]]; then
    if [[ $PROF_TRACE_PAIRED != 1 || -z ${PROF_TRACE_OUT:-} ||
          ! ${PROF_TRACE_EXTRA:-} =~ (^|[[:space:]])(-P|--collection-period)[[:space:]]+[0-9]+:[1-9][0-9]*:1([[:space:]]|$) ]]; then
      echo "prof.sh: paired trace needs PROF_TRACE_PAIRED=1, PROF_TRACE_OUT and explicit collection periods" >&2
      return 2
    fi
  fi

  resolve_rocm_dir || exit 1
  setup_hip_env

  # PROF_TRACE_OUT=DIR keeps the CSV of every traced process (DIR/<pid>_kernel_trace.csv, one per
  # process of a multi-process server, each with its GPU agent ids) instead of printing a summary;
  # PROF_TRACE_EXTRA adds rocprofv3 options (for example a --collection-period).
  if [[ -n "${PROF_TRACE_OUT:-}" ]]; then
    if [[ -e "$PROF_TRACE_OUT" ]]; then
      echo "Error: $PROF_TRACE_OUT already exists; archive it before the next capture" >&2
      return 1
    fi
    mkdir -p "$PROF_TRACE_OUT"
    echo "[trace] kernel trace of: $* -> $PROF_TRACE_OUT" >&2
    if [[ ${PROF_TRACE_PAIRED:-0} == 1 ]]; then
      python3 "$SCRIPT_DIR/analyze_trace.py" --clock-sample "$PROF_TRACE_OUT/before.json"
      exec rocprofv3 --kernel-trace --hip-runtime-trace --hip-graph-trace --hip-event-trace --memory-copy-trace \
        ${PROF_TRACE_EXTRA:-} -d "$PROF_TRACE_OUT" -o "%pid%" --output-format rocpd -- "$@"
    fi
    exec rocprofv3 --kernel-trace ${PROF_TRACE_EXTRA:-} -d "$PROF_TRACE_OUT" -o "%pid%" --output-format csv -- "$@"
  fi

  rocprofv3 --kernel-trace -o "$OUTBASE" --output-format csv -- "$@"
  local TRACE_FILE="${OUTBASE}_kernel_trace.csv"

  if [[ ! -f "$TRACE_FILE" ]]; then
    echo "Error: Kernel trace file not found!"
    exit 1
  fi

  awk -F',' 'NR>1 {
    runtime_us = ($11 - $10)/1000.0
    printf "%s:\n", $8
    printf "  runtime: %.3f us\n", runtime_us
    printf "  block_size: %s\n", $12
    printf "  scratch_size: %s\n", $13
    printf "  vgpr_count: %s\n", $14
    printf "  accum_vgpr_count: %s\n", $15
    printf "  sgpr_count: %s\n", $16
    printf "  workgroup_size: %sx%sx%s\n", $17, $18, $19
    printf "  grid_size: %sx%sx%s\n", $20, $21, $22
    print ""
  }' "$TRACE_FILE"

  rm -f ${OUTBASE}_*.csv
}

att() {
  # Where the decoded capture lands: required, because ATT output is large and belongs wherever the
  # host has room for it; no host's scratch mount is a default. The message names the entry (att_caller).
  if [[ -z "${ATT_OUT_BASE:-}" ]]; then
    echo "Error: $att_caller needs ATT_OUT_BASE (the capture's output directory)" >&2; exit 2
  fi
  local OUTBASE="$ATT_OUT_BASE"

  resolve_rocm_dir || exit 1
  setup_hip_env

  # Ensure output directory's parent exists
  mkdir -p "$(dirname "$OUTBASE")"

  # Never rotate or delete trace data implicitly.  The Stage 2 control plane
  # requires each capture to be archived and hashed before the next one.
  if [[ -d "$OUTBASE" ]]; then
    echo "Error: $OUTBASE already exists; archive it before the next ATT capture"
    return 1
  fi

  # The SQTT trace decoder. On therock it ships in the venv ROCm; on normal images
  # att.sh installs it under /opt/rocm/lib. Pass its dir explicitly via
  # --att-library-path so it is found regardless of whether /opt/rocm exists.
  local DECODER="$ROCM_DIR/lib/librocprof-trace-decoder.so"
  if [[ ! -f "$DECODER" ]]; then
    echo "[WARN] trace decoder not found at $DECODER"
    echo "[HINT] normal ROCm images: run ~/scripts/setup/linux/packages/att.sh to install it"
  fi

  # Optional capture overrides.  Kernel iteration selection is important for ATT:
  # without it rocprofiler normally traces the first matching kernel occurrence,
  # which may be a cold/warmup dispatch rather than the intended steady-state one.
  local ATT_CFG_SOURCE="${ATT_CONFIG_PATH:-$SCRIPT_DIR/att.json}"
  local ATT_CFG="$ATT_CFG_SOURCE"
  local GENERATED_ATT_CFG=0
  if [[ ! -f "$ATT_CFG_SOURCE" ]]; then
    echo "Error: ATT config does not exist: $ATT_CFG_SOURCE"
    return 1
  fi
  if [[ -n "${ATT_KERNEL_REGEX:-}" || -n "${ATT_KERNEL_ITERATION_RANGE:-}" || \
        -n "${ATT_KERNEL_EXCLUDE_REGEX:-}" || -n "${ATT_BUFFER_SIZE:-}" || \
        -n "${ATT_TARGET_CU:-}" || -n "${ATT_SHADER_ENGINE_MASK:-}" || \
        -n "${ATT_SIMD_SELECT:-}" || -n "${ATT_PERFCOUNTERS+x}" || \
        -n "${ATT_PERFCOUNTER_CTRL:-}" ]]; then
    ATT_CFG="$(mktemp --suffix=.att.json)"
    GENERATED_ATT_CFG=1
    python3 - "$ATT_CFG_SOURCE" "$ATT_CFG" <<'PY'
import json
import os
import sys

source, destination = sys.argv[1:]
with open(source, encoding="utf-8") as stream:
    config = json.load(stream)
for job in config["jobs"]:
    if os.environ.get("ATT_KERNEL_REGEX"):
        job["kernel_include_regex"] = os.environ["ATT_KERNEL_REGEX"]
    if os.environ.get("ATT_KERNEL_ITERATION_RANGE"):
        job["kernel_iteration_range"] = os.environ["ATT_KERNEL_ITERATION_RANGE"]
    if os.environ.get("ATT_KERNEL_EXCLUDE_REGEX"):
        job["kernel_exclude_regex"] = os.environ["ATT_KERNEL_EXCLUDE_REGEX"]
    if os.environ.get("ATT_BUFFER_SIZE"):
        job["att_buffer_size"] = os.environ["ATT_BUFFER_SIZE"]
    if os.environ.get("ATT_TARGET_CU"):
        job["att_target_cu"] = int(os.environ["ATT_TARGET_CU"], 0)
    if os.environ.get("ATT_SHADER_ENGINE_MASK"):
        job["att_shader_engine_mask"] = os.environ["ATT_SHADER_ENGINE_MASK"]
    if os.environ.get("ATT_SIMD_SELECT"):
        job["att_simd_select"] = int(os.environ["ATT_SIMD_SELECT"], 0)
    if "ATT_PERFCOUNTERS" in os.environ:
        counters = [name.strip() for name in os.environ["ATT_PERFCOUNTERS"].split(",") if name.strip()]
        job["att_perfcounters"] = ", ".join(counters)
        if counters and "ATT_PERFCOUNTER_CTRL" not in os.environ:
            job["att_perfcounter_ctrl"] = 3
    if os.environ.get("ATT_PERFCOUNTER_CTRL"):
        job["att_perfcounter_ctrl"] = int(os.environ["ATT_PERFCOUNTER_CTRL"], 0)
with open(destination, "w", encoding="utf-8") as stream:
    json.dump(config, stream, indent=2, sort_keys=True)
    stream.write("\n")
PY
  fi
  if [[ -n "${ATT_KERNEL_REGEX:-}" ]]; then
    echo "[ATT] kernel filter: $ATT_KERNEL_REGEX"
  fi
  if [[ -n "${ATT_KERNEL_ITERATION_RANGE:-}" ]]; then
    echo "[ATT] kernel iteration range: $ATT_KERNEL_ITERATION_RANGE"
  fi
  if [[ -n "${ATT_TARGET_CU:-}" || -n "${ATT_SHADER_ENGINE_MASK:-}" || -n "${ATT_SIMD_SELECT:-}" ]]; then
    echo "[ATT] placement: target_cu=${ATT_TARGET_CU:-config} se_mask=${ATT_SHADER_ENGINE_MASK:-config} simd=${ATT_SIMD_SELECT:-config}"
  fi
  if [[ -n "${ATT_PERFCOUNTERS+x}" ]]; then
    echo "[ATT] performance counters: ${ATT_PERFCOUNTERS:-<none>}"
  fi

  # rocprofv3 1.2.2 guards the SIMD export with a truthiness check.  The
  # integer ID 0 therefore falls through to the gfx10+ default (SIMD 3) even
  # though the effective input config says 0.  Export the runtime parameter
  # explicitly so the decoded waves match the requested SIMD ID.
  if [[ -n "${ATT_SIMD_SELECT:-}" ]]; then
    export ROCPROF_ATT_PARAM_SIMD_SELECT="$ATT_SIMD_SELECT"
  fi

  echo "[ATT] Profiling: $*"
  echo "[ATT] Output directory: $OUTBASE"
  echo "[ATT] ROCm: $ROCM_DIR"

  local ROCPROF_STATUS=0
  # rocprofv3 1.2.2 gives the command-line att_serialize_all option an
  # explicit false default, then rejects a true value from an input file as a
  # conflict.  Repeat the required true value on the command line so both
  # sources agree while retaining the archived effective config.
  rocprofv3 \
    --att-serialize-all true \
    --att-library-path "$ROCM_DIR/lib" \
    --preload "$ROCM_DIR/lib/libamdhip64.so" \
    -i "$ATT_CFG" \
    -d "$OUTBASE" -- "$@" || ROCPROF_STATUS=$?

  if [[ -d "$OUTBASE" ]]; then
    cp "$ATT_CFG" "$OUTBASE/effective_att_config.json"
    {
      echo "ATT_KERNEL_REGEX=${ATT_KERNEL_REGEX:-}"
      echo "ATT_KERNEL_ITERATION_RANGE=${ATT_KERNEL_ITERATION_RANGE:-}"
      echo "ATT_KERNEL_EXCLUDE_REGEX=${ATT_KERNEL_EXCLUDE_REGEX:-}"
      echo "ATT_BUFFER_SIZE=${ATT_BUFFER_SIZE:-}"
      echo "ATT_TARGET_CU=${ATT_TARGET_CU:-}"
      echo "ATT_SHADER_ENGINE_MASK=${ATT_SHADER_ENGINE_MASK:-}"
      echo "ATT_SIMD_SELECT=${ATT_SIMD_SELECT:-}"
      echo "ATT_PERFCOUNTERS=${ATT_PERFCOUNTERS:-}"
      echo "ATT_PERFCOUNTER_CTRL=${ATT_PERFCOUNTER_CTRL:-}"
      echo "ROCPROF_ATT_PARAM_SIMD_SELECT=${ROCPROF_ATT_PARAM_SIMD_SELECT:-}"
      echo "ROCM_DIR=$ROCM_DIR"
    } > "$OUTBASE/effective_att_environment.txt"
  fi
  [[ $GENERATED_ATT_CFG -eq 1 ]] && rm -f "$ATT_CFG"
  if [[ $ROCPROF_STATUS -ne 0 ]]; then
    return "$ROCPROF_STATUS"
  fi

  # A null code listing also occurs when no waves were captured. Check each dispatch
  # separately: other dispatches in the same run may have waves or even decode normally.
  local UNDECODED=() DISPATCHES=0 CODE UI WAVE REASON
  for CODE in "$OUTBASE"/ui_output_agent_*_dispatch_*/code.json; do
    [[ -f "$CODE" ]] || continue
    DISPATCHES=$((DISPATCHES + 1))
    if grep -q '"code":null' "$CODE"; then
      UI=${CODE%/*}
      UNDECODED+=("${UI##*/}")
      REASON="wave capture unknown"
      if [[ -f "$UI/filenames.json" ]] && grep -Eq '"wave_filenames"[[:space:]]*:[[:space:]]*null' "$UI/filenames.json"; then
        REASON="no wave files (empty capture, check placement and SIMD selection)"
      fi
      for WAVE in "$UI"/se*_sm*_sl*_wv*.json; do
        [[ -f "$WAVE" ]] || continue
        REASON="wave files present but no instructions attributed (check decoder logs)"
        break
      done
      echo "[ATT] ${UI##*/}: $REASON" >&2
    fi
  done
  if [[ ${#UNDECODED[@]} -gt 0 ]]; then
    printf '%s\n' "${UNDECODED[@]}" > "$OUTBASE/undecoded_dispatches.txt"
    echo "[ATT] ${#UNDECODED[@]} of $DISPATCHES dispatches were not decoded (listed in $OUTBASE/undecoded_dispatches.txt). See README 'Undecoded dispatches'." >&2
    if [[ "${ATT_ALLOW_UNDECODED:-0}" != 1 ]]; then
      return 3
    fi
  fi

  # Check if output was generated
  if [[ -d "$OUTBASE" ]]; then
    echo ""
    echo "[ATT] Output generated in: $OUTBASE"
    echo "[ATT] Files:"
    ls -la "$OUTBASE"/*.csv 2>/dev/null || echo "  (no CSV files)"
    ls -la "$OUTBASE"/*.json 2>/dev/null || echo "  (no JSON files)"
  else
    echo "[ATT] Warning: No output directory created"
  fi
}

# windows SPEC [SCALE]: SPEC is "DELAY:TIME:REPEAT ..." in rocprofv3's --collection-period form; print it with every
# triplet of REPEAT N written as N triplets of REPEAT 1 (rocprofv3 1.4.2 recorded one window for a triplet whose repeat
# was not 1: README "Trace a busy server in windows"), each number times SCALE (default 1; 1000 for
# --collection-period-unit msec). Exit 2 on a triplet that is not three non-negative integers.
windows() {
  local spec=${1:-} scale=${2:-1} t d dur n i out=()
  [[ -n $spec && $scale =~ ^[1-9][0-9]*$ ]] || { echo "prof.sh windows: usage: windows 'D:T:N ...' [SCALE]" >&2; return 2; }
  for t in $spec; do
    [[ $t =~ ^[0-9]+:[0-9]+:[0-9]+$ ]] || { echo "prof.sh windows: '$t' is not DELAY:TIME:REPEAT" >&2; return 2; }
    IFS=: read -r d dur n <<<"$t"
    for ((i = 0; i < n; i++)); do out+=("$((d * scale)):$((dur * scale)):1"); done
  done
  echo "${out[*]}"
}

# --- Main entry point ---
# As a launcher stand-in (for example an amd-tracking recipe's TS_BIN, which is exec'd with the
# server's arguments only): PROF_WRAP_BIN=<real launcher> makes `prof.sh ARGS...` mean
# `prof.sh trace <real launcher> ARGS...` (use it with PROF_TRACE_OUT); with PROF_WRAP_MODE=att it means
# `prof.sh att <real launcher> ARGS...` (the ATT_* variables select the capture; ATT_OUT_BASE is required).
att_caller="prof.sh att"
if [[ -n "${PROF_WRAP_BIN:-}" ]]; then
  wrap_bin=$PROF_WRAP_BIN
  wrap_mode=${PROF_WRAP_MODE:-trace}
  unset PROF_WRAP_BIN PROF_WRAP_MODE
  case "$wrap_mode" in
    trace) trace "$wrap_bin" "$@" ;;
    att) att_caller="PROF_WRAP_MODE=att"; att "$wrap_bin" "$@" ;;
    *) echo "Error: PROF_WRAP_MODE must be trace or att, got '$wrap_mode'" >&2; exit 2 ;;
  esac
  exit $?
fi
if [[ ${1:-} == windows ]]; then
  shift
  windows "$@"
  exit $?
fi
if [[ $# -lt 2 ]]; then
  show_usage
fi

MODE="$1"
shift

case "$MODE" in
  trace) trace "$@" ;;
  att) att "$@" ;;
  *)       show_usage ;;
esac
