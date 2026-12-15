#!/usr/bin/env bash
# dep8-hour-analyze.sh [--dry-run] TK POINT OUT
# The analysis of a DEP8 AgentX hour, partial, crashed or completed, over explicit UTC windows, against a TokenSpeed reference
# point and a vLLM point: every number comes from the toolkit's committed tools, which it only calls. CPU only;
# writes OUT/*, one file a command.
#   TK     a toolkit checkout (jerryyin/scripts) with tokenspeed/serving/batch_log.py memory-dump
#   POINT  the hour's kept point (serving/keep_point.sh): server.stderr.log, run.json, <client>.json,
#          load-window/samples.jsonl.gz, measure/<client>/admission/samples.jsonl.gz and, when kept, the memory
#          watchdog's memwatch-*.{pickle,json} and lease-status-during.txt (board/gpu-job.sh host memory)
#   OUT    the output directory (created)
#   --dry-run  prints each command (and its output file) instead of running it; reads no input but the watchdog's
#          .json files when present (each rank's last dump) and, with DEP8_WINDOWS=point, the points' window records
# Windows: START,END in ISO 8601 UTC (`2026-12-08T22:16:32.116Z`). A section whose windows are unset is skipped,
# and says so.
#   DEP8_LOAD   the server's load (gpu_activity.py)            DEP8_WARM  the AgentX warm-up
#   DEP8_PROF   the profile's start to the last batch line (a completed hour: the profile's end)
#   DEP8_HANG   a failed hour: the last batch line to the stop (section 2 labels DEP8_PROF profile-to-hang)
#   DEP8_DRAIN  a completed hour: the profile's end to the stop (section 2 labels DEP8_PROF profile); give one
#          of DEP8_HANG and DEP8_DRAIN, or neither
#   DEP8_MEAS   the measured client's whole window (gpu_activity.py `measurement`)
#   DEP8_CRASH  a short window before the failure, binned at 5 s by batch_log.py memory (optional)
#   DEP8_SERVE  line-gaps' window (default DEP8_WARM's start to DEP8_MEAS's end)
#   DEP8_WINDOWS=point  a completed hour's windows from the points' own records, each only where its DEP8_* is unset:
#          DEP8_LOAD = POINT/run.json load_window.window; DEP8_MEAS = POINT/measure/<client>/admission/verdict.json
#          window; DEP8_WARM = AIPerf's 'Phase warmup (warmup) started' to 'Phase profiling (profiling) started'
#          (POINT/aiperf/aiperf.log, local time at run.json server_time_zone.utc_offset); DEP8_PROF = the profiling
#          start + DEP8_PROFILE_S (3600); DEP8_DRAIN = DEP8_PROF's end to DEP8_MEAS's end; and DEP8_REF_WARM,
#          DEP8_REF_PROF the same from DEP8_REF. Printed as `window NAME=START,END (from the point, SECONDS s)` lines.
#          Refused with DEP8_HANG (a failed hour's profile ends at its last batch line, which no record names)
#   DEP8_REF_WARM, DEP8_REF_PROF  the reference point's warm-up and its profile's first seconds, the hour's
#          profile span (gate, step kinds, line gaps)
# Points and settings:
#   DEP8_REF   the TokenSpeed reference point (a DEP8 C=1024 hour); DEP8_VLLM  the vLLM point (its DEP8 C=1024 hour)
#   DEP8_CLIENT the measured client (default agentic-c1024); DEP8_INFERENCEX an InferenceX checkout (section 4)
#   DEP8_RESULT_DIR the hour's AgentX result directory (<run>/<client>/result) for manage_server.py infx-acceptance
#          (optional: a kept point holds no result directory)
#   DEP8_BUDGET, DEP8_ATTEMPT, DEP8_ANY  the hour's prefill budget (tokens a round) and gate intervals (default
#          32768, 14, 14: gate 14/14 at a 32k step); DEP8_REF_BUDGET, DEP8_REF_ATTEMPT, DEP8_REF_ANY the reference's
#          (default 2560, 1, 1: gate off); DEP8_VERIFY_ROWS (6), DEP8_MAX_BATCH (168), DEP8_STALL_MS ("1000 3000")
#   DEP8_VRAM_FULL_GIB  gpu_activity.py --vram-full-gib (default 287.48, MI355X's device VRAM less 0.5 GiB)
#   DEP8_ACTIVITY_ARGS  more gpu_activity.py options for section 2, split on spaces (default none: the tool's own-KFD
#          match). "--own-kfd all" for a server whose DRM VRAM is not its KFD VRAM: with the Iris Engram heap
#          (RECIPE_ENGRAM_HOST_TABLE=off) a rank's DRM VRAM counts the other GPUs' mapped heap, the default match finds
#          no own KFD process and every eviction reads 0
#   DEP8_CUTS ("300 600") agentx_probe.py cut and pair times; DEP8_PAIR_EXTRA_CUTS (optional, e.g. "18", the
#          profile's seconds before a hang) more pair times
#   DEP8_NAME (hour) and DEP8_REF_NAME (ref)  labels; DEP8_SECTIONS (1,2,3,4,5) the sections run:
#     1 memory: batch_log.py memory (whole log, DEP8_CRASH, DEP8_LOAD, DEP8_WARM) and memory-dump of every
#       watchdog dump and of each rank's last (the highest trigger.dump_index among its .json files)
#     2 device: gpu_activity.py VRAM, GTT and KFD evictions per window with the host memory
#     3 admission: gpu_admission.py rejudge --rule-only, without and with the KV-capacity table
#     4 serving: agentx_probe.py cut, pair and settle against both points; infx-acceptance
#     5 step structure: batch_log.py gate, e2e_decompose.py --step-kinds, line-gaps, the vLLM and hour
#       decompositions, pressure and the gap table
#   DEP8_PREFILL_ROUNDS (chunk-model) section 5's hour decomposition: "lines" passes e2e_decompose.py
#       --prefill-rounds-from-lines (a Prefill/Mix round's time is the rank's gap after the next line, the overlap
#       scheduler's lag, booked whole as prefill, for a gated window: at gate 14/14 the default chunk median counts
#       the Mix rounds as decode)
#   DEP8_ACCEPTANCE  the hour's acceptance from the server counters (e.g. infx-acceptance's), given to the gap
#       table as --gap-acceptance tokenspeed=A in place of its batch lines' mean (optional)
#   DEP8_STEP_WINDOWS ("warmup") the windows section 5's step kinds, hour decomposition, pressure and gap table
#       read: warmup (DEP8_WARM against DEP8_REF_WARM; files step-kinds-s<S>.txt, <NAME>.decompose.*,
#       <NAME>.pressure.json, gap-table.txt), profile (DEP8_PROF against DEP8_REF_PROF; the same files with
#       -profile after the step kinds' and the hour's names, gap-table-profile.txt), or "warmup profile"
# AMD_TRACKING_ROOT (an amd-tracking checkout) is needed by sections 3 and 4 (gpu_admission.py, manage_server.py).
# Commands that may fail on a partial hour (sections 3, 4, step kinds, the gap table) record `exit N` in their file
# and the analysis goes on; any other failure stops it.
set -euo pipefail
DRY=0
if [ "${1:-}" = "--dry-run" ]; then DRY=1; shift; fi
if [ $# -ne 3 ]; then
  echo "usage: dep8-hour-analyze.sh [--dry-run] TK POINT OUT (windows and points in DEP8_* variables, see the header)" >&2
  exit 2
fi
TK=$1 P=$2 OUT=$3
[ "$DRY" = 1 ] || [ -f "$TK/tokenspeed/serving/batch_log.py" ] || { echo "dep8-hour-analyze.sh: $TK is no toolkit" >&2; exit 2; }
[ "$DRY" = 1 ] || [ -f "$P/server.stderr.log" ] || { echo "dep8-hour-analyze.sh: $P has no server.stderr.log" >&2; exit 2; }
SECTIONS=${DEP8_SECTIONS:-1,2,3,4,5}
CLIENT=${DEP8_CLIENT:-agentic-c1024}
NAME=${DEP8_NAME:-hour} REFNAME=${DEP8_REF_NAME:-ref}
BUDGET=${DEP8_BUDGET:-32768} ATTEMPT=${DEP8_ATTEMPT:-14} ANY=${DEP8_ANY:-14}
REF_BUDGET=${DEP8_REF_BUDGET:-2560} REF_ATTEMPT=${DEP8_REF_ATTEMPT:-1} REF_ANY=${DEP8_REF_ANY:-1}
VERIFY=${DEP8_VERIFY_ROWS:-6} MAXB=${DEP8_MAX_BATCH:-168} STALLS=${DEP8_STALL_MS:-1000 3000}
VFULL=${DEP8_VRAM_FULL_GIB:-287.48} CUTS=${DEP8_CUTS:-300 600} XCUTS=${DEP8_PAIR_EXTRA_CUTS:-}
LOAD=${DEP8_LOAD:-} WARM=${DEP8_WARM:-} PROF=${DEP8_PROF:-} HANG=${DEP8_HANG:-} MEAS=${DEP8_MEAS:-}
DRAIN=${DEP8_DRAIN:-} STEPW=${DEP8_STEP_WINDOWS:-warmup}
PREFILL_ROUNDS=${DEP8_PREFILL_ROUNDS:-chunk-model} ACCEPT=${DEP8_ACCEPTANCE:-}
case $PREFILL_ROUNDS in
  chunk-model) PR=() ;;
  lines) PR=(--prefill-rounds-from-lines) ;;
  *) echo "dep8-hour-analyze.sh: DEP8_PREFILL_ROUNDS is chunk-model or lines, got '$PREFILL_ROUNDS'" >&2; exit 2 ;;
esac
GA=(); if [ -n "$ACCEPT" ]; then GA=(--gap-acceptance "tokenspeed=$ACCEPT"); fi
if [ -n "$HANG" ] && [ -n "$DRAIN" ]; then
  echo "dep8-hour-analyze.sh: give DEP8_HANG (a failed hour) or DEP8_DRAIN (a completed one), not both" >&2; exit 2
fi
for W in $STEPW; do
  case $W in warmup|profile) ;; *)
    echo "dep8-hour-analyze.sh: DEP8_STEP_WINDOWS takes warmup and profile, got '$W'" >&2; exit 2 ;;
  esac
done
[ -n "${STEPW// /}" ] || { echo "dep8-hour-analyze.sh: DEP8_STEP_WINDOWS is empty" >&2; exit 2; }
CRASH=${DEP8_CRASH:-} REF_WARM=${DEP8_REF_WARM:-} REF_PROF=${DEP8_REF_PROF:-}
REF=${DEP8_REF:-}
case ${DEP8_WINDOWS:-} in
  '') ;;
  point)
    [ -z "$HANG" ] || { echo "dep8-hour-analyze.sh: DEP8_WINDOWS=point derives a completed hour's windows; not with DEP8_HANG" >&2; exit 2; }
    point_windows() {  # POINT -> LOAD, WARM, PROF, DRAIN, MEAS, one a line (see the header)
      python3 - "$1" "$CLIENT" "${DEP8_PROFILE_S:-3600}" <<'PY'
import datetime as dt, json, re, sys
point, client, profile_s = sys.argv[1], sys.argv[2], float(sys.argv[3])
run = json.load(open(f"{point}/run.json"))
off = run["server_time_zone"]["utc_offset"]
tz = dt.timezone(dt.timedelta(hours=int(off[0] + off[1:3]), minutes=int(off[0] + off[4:6])))
starts = {}
for line in open(f"{point}/aiperf/aiperf.log", errors="replace"):
    m = re.match(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d{3}) .*Phase (warmup|profiling) \((?:warmup|profiling)\) started", line)
    if m and m.group(2) not in starts:
        starts[m.group(2)] = dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S.%f").replace(tzinfo=tz)
iso = lambda t: t.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.") + f"{t.microsecond // 1000:03d}Z"
win = lambda w: f"{w['start_utc']},{w['end_utc']}"
meas = json.load(open(f"{point}/measure/{client}/admission/verdict.json"))["window"]
end = starts["profiling"] + dt.timedelta(seconds=profile_s)
print(win(run["load_window"]["window"]))
print(f"{iso(starts['warmup'])},{iso(starts['profiling'])}")
print(f"{iso(starts['profiling'])},{iso(end)}")
print(f"{iso(end)},{meas['end_utc']}")
print(win(meas))
PY
    }
    span_s() {  # START,END (ISO 8601 UTC) -> the window's seconds, 3 decimals
      python3 -c 'import datetime as d, sys; a, b = (d.datetime.fromisoformat(x.replace("Z", "+00:00")) for x in sys.argv[1].split(",")); print(f"{(b - a).total_seconds():.3f}")' "$1"
    }
    mapfile -t PW < <(point_windows "$P")
    [ ${#PW[@]} = 5 ] || { echo "dep8-hour-analyze.sh: DEP8_WINDOWS=point: no windows from $P" >&2; exit 2; }
    LOAD=${LOAD:-${PW[0]}} WARM=${WARM:-${PW[1]}} PROF=${PROF:-${PW[2]}} DRAIN=${DRAIN:-${PW[3]}} MEAS=${MEAS:-${PW[4]}}
    if [ -n "$REF" ]; then
      mapfile -t RW < <(point_windows "$REF")
      [ ${#RW[@]} = 5 ] || { echo "dep8-hour-analyze.sh: DEP8_WINDOWS=point: no windows from $REF" >&2; exit 2; }
      REF_WARM=${REF_WARM:-${RW[1]}} REF_PROF=${REF_PROF:-${RW[2]}}
    fi
    # the sections check DEP8_* by name (need): the derived windows stand in for them
    for v in LOAD WARM PROF DRAIN MEAS REF_WARM REF_PROF; do
      [ -n "${!v}" ] || continue
      printf -v "DEP8_$v" '%s' "${!v}"
      echo "window $v=${!v} (from the point, $(span_s "${!v}") s)"
    done ;;
  *) echo "dep8-hour-analyze.sh: DEP8_WINDOWS is point or unset, got '${DEP8_WINDOWS}'" >&2; exit 2 ;;
esac
SERVE=${DEP8_SERVE:-}
if [ -z "$SERVE" ] && [ -n "$WARM" ] && [ -n "$MEAS" ]; then SERVE="${WARM%%,*},${MEAS#*,}"; fi
VP=${DEP8_VLLM:-} IX=${DEP8_INFERENCEX:-}
BL=$TK/tokenspeed/serving/batch_log.py
DEC=$TK/tokenspeed/serving/e2e_decompose.py
PROBE=$TK/serving/agentx_probe.py
CP=$P/$CLIENT.json
[ "$DRY" = 1 ] || mkdir -p "$OUT"
want() { [[ ",$SECTIONS," == *",$1,"* ]]; }
show() { # show FILE CMD...: the command as one shell line
  local f=$1; shift
  printf '+'; printf ' %q' "$@"; printf ' > %q\n' "$OUT/$f"
}
run() { # run FILE CMD...: CMD's stdout to OUT/FILE; a failure stops the analysis
  local f=$1; shift
  if [ "$DRY" = 1 ]; then show "$f" "$@"; return 0; fi
  "$@" > "$OUT/$f"
}
soft() { # soft FILE CMD...: CMD's stdout and stderr to OUT/FILE; a failure is recorded there as `exit N`
  local f=$1 rc=0; shift
  if [ "$DRY" = 1 ]; then show "$f" "$@"; return 0; fi
  "$@" > "$OUT/$f" 2>&1 || rc=$?
  if [ "$rc" != 0 ]; then echo "exit $rc" >> "$OUT/$f"; echo "$f: exit $rc" >&2; fi
}
skip() { echo "== section $1 skipped: $2"; }
need() { # need SECTION VAR...: true when every named variable is set, else says which are not
  local s=$1 v missing=(); shift
  for v in "$@"; do [ -n "${!v:-}" ] || missing+=("$v"); done
  [ ${#missing[@]} = 0 ] && return 0
  skip "$s" "unset ${missing[*]}"; return 1
}
amdt() { [ "$DRY" = 1 ] || [ -n "${AMD_TRACKING_ROOT:-}" ] || { skip "$1" "AMD_TRACKING_ROOT unset"; return 1; }; }

if want 1; then
  echo "== 1. memory records and the watchdog's dumps"
  run mem-all.txt python3 "$BL" memory "$P/server.stderr.log" --bin-s 60 --before 20
  run mem-all.json python3 "$BL" memory "$P/server.stderr.log" --bin-s 60 --before 20 --json
  if [ -n "$CRASH" ]; then run mem-crash.txt python3 "$BL" memory "$P/server.stderr.log" --window "$CRASH" --bin-s 5 --before 20; fi
  if [ -n "$LOAD" ]; then run mem-load.txt python3 "$BL" memory "$P/server.stderr.log" --window "$LOAD" --bin-s 60 --before 5; fi
  if [ -n "$WARM" ]; then run mem-warm.txt python3 "$BL" memory "$P/server.stderr.log" --window "$WARM" --bin-s 60 --before 5; fi
  shopt -s nullglob
  DUMPS=("$P"/memwatch-*.pickle)
  shopt -u nullglob
  if [ ${#DUMPS[@]} = 0 ] && [ "$DRY" = 0 ]; then
    echo "no memwatch-*.pickle in $P: no dumps read"
  else
    [ ${#DUMPS[@]} -gt 0 ] || DUMPS=("$P/memwatch-*.pickle")
    run dumps-all.txt python3 "$BL" memory-dump "${DUMPS[@]}" --top 8 --frames 4
    # each rank's last dump: the highest trigger.dump_index among its .json files
    mapfile -t LAST < <(python3 - "$P" <<'PY'
import glob, json, sys
best = {}
for f in glob.glob(sys.argv[1] + "/memwatch-*.json"):
    t = json.load(open(f))["trigger"]
    if t["rank"] not in best or t["dump_index"] > best[t["rank"]][0]:
        best[t["rank"]] = (t["dump_index"], f[:-5] + ".pickle")
for r in sorted(best):
    print(best[r][1])
PY
)
    if [ ${#LAST[@]} -gt 0 ] || [ "$DRY" = 1 ]; then
      [ ${#LAST[@]} -gt 0 ] || LAST=("<each rank's last memwatch-*.pickle>")
      run dumps-last.txt python3 "$BL" memory-dump "${LAST[@]}" --top 8 --frames 4
      run dumps-last.json python3 "$BL" memory-dump "${LAST[@]}" --top 8 --frames 4 --json
    else
      echo "no memwatch-*.json in $P: no last dump per rank"
    fi
  fi
fi

if want 2; then
  if need 2 DEP8_LOAD DEP8_WARM DEP8_PROF DEP8_MEAS; then
    echo "== 2. device view: VRAM, GTT and KFD evictions per window, with host memory"
    HM=()
    read -r -a XA <<< "${DEP8_ACTIVITY_ARGS:-}"
    if [ -f "$P/lease-status-during.txt" ] || [ "$DRY" = 1 ]; then HM=(--host-mem "$P/lease-status-during.txt"); fi
    # a failed hour: the profile ran to the last batch line, then the hang; a completed one: the profile, then the drain
    if [ -n "$HANG" ]; then AFTER=(--window "profile-to-hang=$PROF" --window "hang=$HANG")
    elif [ -n "$DRAIN" ]; then AFTER=(--window "profile=$PROF" --window "drain=$DRAIN")
    else AFTER=(--window "profile=$PROF"); fi
    run gpu-activity.txt python3 "$TK/profiling/gpu_activity.py" --samples "$P/load-window/samples.jsonl.gz" \
      --samples "$P/measure/$CLIENT/admission/samples.jsonl.gz" --window "load=$LOAD" --window "warmup=$WARM" \
      "${AFTER[@]}" --window "measurement=$MEAS" --vram-timeline 5 \
      --eviction-timeline 300 --vram-full-gib "$VFULL" "${HM[@]}" "${XA[@]}" --out-json "$OUT/gpu-activity.json"
  fi
fi

if want 3 && amdt 3; then
  echo "== 3. admission"
  soft rejudge.txt python3 "$TK/serving/gpu_admission.py" rejudge --point "$P" --rule-only
  soft rejudge-kv.txt python3 "$TK/serving/gpu_admission.py" rejudge --point "$P" --rule-only \
    --kv-table "$TK/serving/config/kv-capacity/deepseek-v4.1-flash.json"
fi

if want 4 && need 4 DEP8_REF DEP8_VLLM DEP8_INFERENCEX && amdt 4; then
  echo "== 4. serving: windowed AgentX metrics against both points, acceptance"
  CUTARGS=(); for T in $CUTS; do CUTARGS+=(--cut-s "$T"); done
  soft cut.txt python3 "$PROBE" --inferencex "$IX/inferencex-e2e" cut "${CUTARGS[@]}" "$CP"
  for T in $CUTS $XCUTS; do
    soft "pair-$REFNAME-$T.txt" python3 "$PROBE" --inferencex "$IX/inferencex-e2e" pair --cut-s "$T" "$REF/$CLIENT.json" "$CP"
    soft "pair-vllm-$T.txt" python3 "$PROBE" --inferencex "$IX/inferencex-e2e" pair --cut-s "$T" "$VP/$CLIENT.json" "$CP"
  done
  soft "settle-$NAME.txt" python3 "$PROBE" --inferencex "$IX/inferencex-e2e" settle --bin-s 300 "$CP"
  soft "settle-$REFNAME.txt" python3 "$PROBE" --inferencex "$IX/inferencex-e2e" settle --bin-s 300 "$REF/$CLIENT.json"
  soft settle-vllm.txt python3 "$PROBE" --inferencex "$IX/inferencex-e2e" settle --bin-s 300 "$VP/$CLIENT.json"
  if [ -n "${DEP8_RESULT_DIR:-}" ]; then
    soft acceptance.txt python3 "$TK/serving/manage_server.py" infx-acceptance --result-dir "$DEP8_RESULT_DIR" \
      --inferencex "$IX" --engine tokenspeed --output "$OUT/acceptance.json"
  else
    echo "no DEP8_RESULT_DIR: no infx-acceptance"
  fi
fi

if want 5 && need 5 DEP8_WARM DEP8_PROF DEP8_REF DEP8_REF_WARM DEP8_REF_PROF DEP8_VLLM; then
  echo "== 5. step structure: the gate, step kinds, line gaps, decompositions and the gap table"
  G=(--verify-rows "$VERIFY" --max-batch "$MAXB" --parts 1)
  for S in $STALLS; do
    run "gate-$NAME-warmup-s$S.md" python3 "$BL" gate "$P/server.stderr.log" --window "$WARM" "${G[@]}" --attempt "$ATTEMPT" \
      --any "$ANY" --budget "$BUDGET" --stall-ms "$S" --name "$NAME-warmup-s$S"
    run "gate-$NAME-profile-s$S.md" python3 "$BL" gate "$P/server.stderr.log" --window "$PROF" "${G[@]}" --attempt "$ATTEMPT" \
      --any "$ANY" --budget "$BUDGET" --stall-ms "$S" --name "$NAME-profile-s$S"
    run "gate-$REFNAME-warmup-s$S.md" python3 "$BL" gate "$REF/server.stderr.log" --window "$REF_WARM" "${G[@]}" \
      --attempt "$REF_ATTEMPT" --any "$REF_ANY" --budget "$REF_BUDGET" --stall-ms "$S" --name "$REFNAME-warmup-s$S"
    run "gate-$REFNAME-profile-s$S.md" python3 "$BL" gate "$REF/server.stderr.log" --window "$REF_PROF" "${G[@]}" \
      --attempt "$REF_ATTEMPT" --any "$REF_ANY" --budget "$REF_BUDGET" --stall-ms "$S" --name "$REFNAME-profile-s$S"
    for W in $STEPW; do
      if [ "$W" = warmup ]; then HW=$WARM RW=$REF_WARM X=""; else HW=$PROF RW=$REF_PROF X="-profile"; fi
      soft "step-kinds$X-s$S.txt" python3 "$DEC" --step-kinds --decode-log-interval 1 --step-kinds-lag 1 \
        --step-kinds-tol-s 0.02 --verify-rows "$VERIFY" --step-kinds-decode-edges 16,32,64,128,"$MAXB" \
        --step-kinds-mix-edges 20,40,70,100 --step-kinds-stall-ms "$S" --step-kinds-coverage 0.95 \
        --step-kinds-context-age-s 300 --log "$REF/server.stderr.log" --window "$RW" --label "$REFNAME-$W" \
        --log "$P/server.stderr.log" --window "$HW" --label "$NAME-$W"
    done
  done
  if [ -n "$SERVE" ]; then
    run linegaps.txt python3 "$BL" line-gaps 1 "$P/server.stderr.log" --run-record "$P/run.json" --decode-log-interval 1 \
      --window "$SERVE" --summary 1,3,10 --out-json "$OUT/linegaps.json"
  fi
  run "linegaps-$REFNAME-warmup.txt" python3 "$BL" line-gaps 1 "$REF/server.stderr.log" --run-record "$REF/run.json" \
    --decode-log-interval 1 --window "$REF_WARM" --summary 1,3,10
  run vllm.decompose.md env PYTHONPATH="$TK/numerics" python3 "$DEC" --engine vllm --log "$VP/server.stderr.log" \
    --window-from-aiperf "$VP/aiperf/profile_export.jsonl" --server-metrics "$VP/aiperf/server_metrics_export.json" \
    --run-record "$VP/run.json" --label vllm --out-json "$OUT/vllm.decompose.json" --markdown
  for W in $STEPW; do
    if [ "$W" = warmup ]; then HW=$WARM X=""; else HW=$PROF X="-profile"; fi
    H=$NAME$X
    run "$H.decompose.txt" env PYTHONPATH="$TK/numerics" python3 "$DEC" --log "$P/server.stderr.log" --label "$NAME-$W" \
      --window "$HW" --step-table --decode-log-interval 1 "${PR[@]}" --out-json "$OUT/$H.decompose.json"
    run "$H.pressure.json" python3 "$BL" pressure "$P/server.stderr.log" --window "$NAME-$W=$HW" --budget "$BUDGET" --json
    soft "gap-table$X.txt" env PYTHONPATH="$TK/numerics" python3 "$DEC" --gap-table "vllm=$OUT/vllm.decompose.json" \
      --gap-table "tokenspeed=$OUT/$H.decompose.json,$OUT/$H.pressure.json" "${GA[@]}"
  done
fi
echo "== done: $OUT"
