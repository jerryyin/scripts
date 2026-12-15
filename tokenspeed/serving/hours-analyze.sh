#!/usr/bin/env bash
# hours-analyze.sh [--dry-run] TK IX TABLE REF VLLM OUT POINT[=RESULT_DIR] [POINT[=RESULT_DIR] ...]
# The analysis of one configuration's kept DEP8 AgentX hours (serving/keep_point.sh points) beside a TokenSpeed
# reference hour REF and the vLLM hour VLLM (each a kept DEP8 C=1024 hour), calling owner tools only. CPU only; one
# file a command under OUT (OUT/<point>/ per hour, OUT/all/ for the hours together).
#   TK     the toolkit (jerryyin/scripts), a git checkout at a commit (reference_table.py --admission-from needs one)
#   IX     an InferenceX checkout              TABLE  a reference_table.py table.json (the published rows)
#   RESULT_DIR  the hour's AgentX result directory (<run>/agentic-c1024/result) for infx-acceptance (optional)
# dep8-hour-analyze.sh and post.sh are this file's siblings (the toolkit's tokenspeed/serving/).
# Per hour:
#   dep8/    dep8-hour-analyze.sh with DEP8_WINDOWS=point (windows and their seconds from the point's records),
#            DEP8_REF=REF, DEP8_VLLM=VLLM, sections HA_SECTIONS (default 2,3,4,5): device view with host memory,
#            admission rejudge, settle/cut/pair and infx-acceptance, the gate and step structure over the profile
#            (DEP8_STEP_WINDOWS=profile, DEP8_PREFILL_ROUNDS=lines, DEP8_MAX_BATCH=HA_MAX_BATCH default 160, the
#            hour's and REF's gate 14/14 at budget 32768)
#   prefix-share.txt   batch_log.py prefix-share over AIPerf's profiling window, with the theoretical share
#   step-makeup.md     batch_log.py step-makeup over the profile window (verify rows 6, threshold 8192)
#   post.out           post.sh: each admission window's verdict, VRAM peak, minimum free and KFD evicted s per GPU
#                      (with the point's lease-status-during.txt as --host-mem and POST_ACTIVITY_ARGS=HA_ACTIVITY_ARGS,
#                      default "--own-kfd all": the configuration's Iris Engram heap puts a rank's DRM VRAM above the
#                      device, so gpu_activity.py's DRM match finds no own KFD process; dep8/'s section 2 has that
#                      default match and reads every eviction 0); post.json, post.txt gpu_activity.py's report
#   requests.txt       agentx_probe.py requests VLLM POINT: the same trace turns' ISL difference and OSL equality
# All hours (OUT/all/):
#   position/          reference_table.py --position --engine-point of every POINT, REF and VLLM against TABLE
#   compare-*.md       numerics/range_compare.py over position/positioning.json's repetitions: the hours' median
#                      [min, max] against REF and VLLM (ratio of medians, conservative bounds, overlap verdict),
#                      and each later hour against the first (the spread between hours)
#   emit-diff.txt      serving/emit_record_diff.py of the first hour's emit record against the others'
# AMD_TRACKING_ROOT (an amd-tracking checkout) is needed by dep8-hour-analyze.sh's sections 3 and 4.
# HA_REF_EXTRA: more reference hours, space-separated kept points, pooled with REF into ref.csv (median [min, max] of
# all reference hours) and positioned with them, e.g. a baseline's two kept hours as REF and HA_REF_EXTRA; dep8/
# still reads REF alone (unset: REF alone). HA_REF_LABEL (default r17) names the reference table and ratio
# (--table LABEL=ref.csv, --ratio hours/LABEL).
set -euo pipefail
DRY=0; if [ "${1:-}" = "--dry-run" ]; then DRY=1; shift; fi
[ $# -ge 7 ] || { sed -n '2,/^set -euo pipefail$/p' "$0" | sed '$d' >&2; exit 2; }
TK=$1 IX=$2 TABLE=$3 REF=$4 VP=$5 OUT=$6; shift 6
G=$(cd "$(dirname "$0")" && pwd)
BL=$TK/tokenspeed/serving/batch_log.py
RC=$TK/numerics/range_compare.py
METRICS=(tput_per_gpu output_tput_per_gpu intvty_p90 intvty_median ttft_median_s ttft_p90_s requests acceptance_length)
EXTRA=(request_errors)  # summarized, not compared (a ratio of 0 errors is undefined)
run() {  # run FILE CMD...: CMD's stdout and stderr to FILE (or the command with --dry-run); a failure is recorded
  local f=$1 rc=0; shift
  if [ "$DRY" = 1 ]; then printf '+'; printf ' %q' "$@"; printf ' > %q\n' "$f"; return 0; fi
  "$@" > "$f" 2>&1 || rc=$?
  [ "$rc" = 0 ] || { echo "exit $rc" >> "$f"; echo "$f: exit $rc" >&2; }
}
NAMES=(); POINTS=()
for a in "$@"; do
  p=${a%%=*} r=; [ "$a" = "$p" ] || r=${a#*=}
  n=$(basename "$p"); NAMES+=("$n"); POINTS+=("$p")
  o=$OUT/$n; [ "$DRY" = 1 ] || mkdir -p "$o"
  DA=(env DEP8_WINDOWS=point DEP8_REF="$REF" DEP8_VLLM="$VP" DEP8_INFERENCEX="$IX" DEP8_SECTIONS="${HA_SECTIONS:-2,3,4,5}"
    DEP8_NAME="$n" DEP8_REF_NAME="$(basename "$REF")" DEP8_REF_BUDGET=32768 DEP8_REF_ATTEMPT=14 DEP8_REF_ANY=14
    DEP8_MAX_BATCH="${HA_MAX_BATCH:-160}" DEP8_PREFILL_ROUNDS=lines DEP8_STEP_WINDOWS=profile DEP8_RESULT_DIR="$r")
  run "$o/dep8.txt" "${DA[@]}" bash "$G/dep8-hour-analyze.sh" "$TK" "$p" "$o/dep8"
  # the profile window, as dep8-hour-analyze.sh derives it from the point
  PROF=$("${DA[@]}" DEP8_SECTIONS=2 bash "$G/dep8-hour-analyze.sh" --dry-run "$TK" "$p" "$o/dep8" | sed -n 's/^window PROF=\([^ ]*\) .*/\1/p')
  run "$o/prefix-share.txt" python3 "$BL" prefix-share "$p/server.stderr.log" --aiperf-dir "$p/aiperf" --gpus 8 \
    --verify-rows 6 --run-record "$p/run.json"
  run "$o/step-makeup.md" python3 "$BL" step-makeup "$p/server.stderr.log" --window "${PROF:-unknown}" --verify-rows 6 \
    --threshold 8192 --no-memory --name "$n"
  run "$o/post.out" env POST_ACTIVITY_ARGS="${HA_ACTIVITY_ARGS---own-kfd all}" bash "$G/post.sh" "$TK" "$p" "$o/post.json" \
    "$p/lease-status-during.txt"
  run "$o/requests.txt" python3 "$TK/serving/agentx_probe.py" --inferencex "$IX/inferencex-e2e" requests \
    "$VP/agentic-c1024.json" "$p/agentic-c1024.json"
done
A=$OUT/all; [ "$DRY" = 1 ] || mkdir -p "$A"
read -r -a RX <<< "${HA_REF_EXTRA:-}"; RL=${HA_REF_LABEL:-r17}
RA=("$REF" "${RX[@]}"); RN=(); for p in "${RA[@]}"; do RN+=("$(basename "$p")"); done
PA=(); for p in "${POINTS[@]}" "${RA[@]}" "$VP"; do PA+=(--point "$p"); done
run "$A/position.txt" python3 "$TK/serving/reference_table.py" --position "$TABLE" "${PA[@]}" --inferencex "$IX/inferencex-e2e" \
  --toolkit "$TK" --min-repetitions 1 --dataset semianalysisai/cc-traces-weka-062126 --min-benchmark-duration-s 3600 \
  --admission-from "$TK" --admission-kv-table "$TK/serving/config/kv-capacity/deepseek-v4.1-flash.json" --engine-point \
  --out "$A/position"
POS=$A/position/positioning.json
MA=(); for m in "${METRICS[@]}"; do MA+=(--metric "$m"); done
SA=("${MA[@]}"); for m in "${EXTRA[@]}"; do SA+=(--metric "$m"); done
sel() { local IFS='|'; echo "point~^($*)$"; }
run "$A/hours.csv" python3 "$RC" summarize "$POS" --rows-field repetitions --key conc --where "$(sel "${NAMES[@]}")" "${SA[@]}"
run "$A/ref.csv" python3 "$RC" summarize "$POS" --rows-field repetitions --key conc --where "$(sel "${RN[@]}")" "${SA[@]}"
run "$A/vllm.csv" python3 "$RC" summarize "$POS" --rows-field repetitions --key conc --where "$(sel "$(basename "$VP")")" "${SA[@]}"
run "$A/compare-ref-vllm.md" python3 "$RC" compare --table hours="$A/hours.csv" --table vllm="$A/vllm.csv" \
  --table "$RL=$A/ref.csv" --key conc "${MA[@]}" --ratio hours/vllm --ratio "hours/$RL" --bounds --ratio-digits 4
for i in "${!NAMES[@]}"; do
  run "$A/hour-$i.csv" python3 "$RC" summarize "$POS" --rows-field repetitions --key conc --where "$(sel "${NAMES[$i]}")" "${SA[@]}"
done
for i in "${!NAMES[@]}"; do
  [ "$i" -gt 0 ] || continue
  run "$A/compare-spread-$i.md" python3 "$RC" compare --table "${NAMES[$i]}=$A/hour-$i.csv" --table "${NAMES[0]}=$A/hour-0.csv" \
    --key conc "${MA[@]}" --ratio "${NAMES[$i]}/${NAMES[0]}" --ratio-digits 4
done
E=(); for p in "${POINTS[@]}"; do for f in "$p"/*.emit.json; do E+=("$f"); break; done; done
if [ "${#E[@]}" -gt 1 ] || [ "$DRY" = 1 ]; then
  run "$A/emit-diff.txt" python3 "$TK/serving/emit_record_diff.py" "${E[@]}" --mask-env MODEL_PATH
fi
echo "== done: $OUT"
