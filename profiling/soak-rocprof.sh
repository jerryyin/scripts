#!/usr/bin/env bash
# soak-rocprof.sh CMD [ARG...]: run CMD (a test file's pytest or torchrun) under rocprofv3 kernel tracing in
# collection windows, with the rocprofv3 options of a served traced start (signal handlers off, msec units, one
# DELAY:TIME:1 triplet a window), through the toolkit's profiling/prof.sh trace (rocprofv3 then traces every rank
# torchrun starts, one CSV a process). It is the toolkit tokenspeed/tests-job.sh's TESTS_JOB_WRAP for a soak under
# the tracer (a hang seen only under tracing), e.g.
#   TESTS_JOB_WRAP="bash $TK/profiling/soak-rocprof.sh" SOAK_TK=$TK SOAK_TRACE_OUT=$OUT/ktrace \
#   SOAK_TRACE_WINDOWS=60:5:1,15:5:30 bash $TK/tokenspeed/tests-job.sh --torchrun 8 LOG_DIR TREE TEST_FILE
# Env (each required): SOAK_TK the toolkit (jerryyin/scripts) tree; SOAK_TRACE_OUT the trace directory (must not
# exist: prof.sh refuses it); SOAK_TRACE_WINDOWS the windows in seconds, comma-separated DELAY:TIME:REPEAT words
# (prof.sh windows' spec, scaled by 1000 to msec), e.g. 60:5:1,15:5:30 (5 s at 60 s, then 30 windows of 5 s every
# 20 s).
# Exit: CMD's status under rocprofv3 (prof.sh trace execs it); 2 when a variable is missing or the windows are refused.
set -euo pipefail
for v in SOAK_TK SOAK_TRACE_OUT SOAK_TRACE_WINDOWS; do
  [[ -n ${!v:-} ]] || { echo "soak-rocprof.sh: set $v" >&2; exit 2; }
done
[[ $# -ge 1 ]] || { echo "soak-rocprof.sh: usage: soak-rocprof.sh CMD [ARG...]" >&2; exit 2; }
export PROF_TRACE_OUT=$SOAK_TRACE_OUT
period=$(bash "$SOAK_TK/profiling/prof.sh" windows "${SOAK_TRACE_WINDOWS//,/ }" 1000) || exit 2
PROF_TRACE_EXTRA="--disable-signal-handlers true --collection-period-unit msec --collection-period $period"
export PROF_TRACE_EXTRA
exec bash "$SOAK_TK/profiling/prof.sh" trace "$@"
