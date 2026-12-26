#!/usr/bin/env bash
# keep_point.sh [--failed REASON] [--emit FILE] RUN_DIR REC_DIR MEASURE DEST [EXTRA_FILE ...]
# keep_point.sh --eval [--emit FILE] RUN_DIR REC_DIR CLIENTS DEST [EXTRA_FILE ...]
# keep_point.sh --files DEST FILE [FILE ...]
#
# Keep one measured point for later rounds: copy what a manage_server.py run directory (RUN_DIR)
# and its locked-job.sh record directory (REC_DIR) hold for client MEASURE (e.g. agentic-c1) into
# DEST, in the layout `reference_table.py --position --point DEST` reads, and write DEST/SHA256SUMS.
# EXTRA_FILEs (the emitted job and its .emit.json) are copied to DEST as they are named.
#
# The emit record (the JSON `manage_server.py run --emit-job` prints) must be kept as DEST/*.emit.json:
# the toolkit's `gpu_admission.py rejudge --kv-table` reads the point's layout only from a *.emit.json
# with "config" (point_layout()). The emit record is --emit FILE, else, when no EXTRA_FILE is named
# *.emit.json, the one EXTRA_FILE named emit.json. When its name does not end in .emit.json it is kept
# as DEST/<job>.emit.json (and not under its own name), <job> = its "emitted_job" file name without .sh,
# else RUN_DIR's name: a rename rather than a refusal, because the content is the record and only the
# name hid it. Refused (exit 2, nothing written): an emit record that is not a JSON object with a
# non-empty "config", two EXTRA_FILEs named emit.json without --emit, a kept name another EXTRA_FILE
# has. Without any emit record keep_point warns that rejudge will find no layout.
#
#   DEST/<MEASURE>.json, <MEASURE>.acceptance.json   InferenceX aggregate and acceptance
#   DEST/aiperf/                                     profile_export.jsonl, server_metrics_export.json,
#                                                    benchmark_command.txt, aiperf.log (AIPerf's log)
#   DEST/run.json server-capacity.json kv-capacity-check.json server.json job-events.log
#   DEST/server.stdout.log server.stderr.log client-<i>.stdout.log client-<i>.stderr.log
#   DEST/services/<log name>                         the logs of the recipe's own services (a reference recipe's
#                                                    services/service in the run's recipe record, run.json
#                                                    records.recipe_argv: ATOM's Mooncake master and owners, vLLM's
#                                                    UMBP sidecar), wherever the record names them (ATOM's recipe
#                                                    keeps them under the run directory by default, SERVER_RUN_DIR),
#                                                    when present; a name two services share is kept as
#                                                    <service>-<name>
#   DEST/otlp-traces.jsonl otlp-sink.json otlp-sink.log  the job's OTLP spans, the sink's counters and log
#                                                    (manage_server.py run --otlp-sink), when the run has them
#   DEST/smoke/smoke.json DEST/routing.txt           the start's smoke completion (the client named smoke) and
#                                                    the gateway's routing counters (a routing_probe.sh client
#                                                    step), when the run has them: a start check re-judges the
#                                                    kept point from them (check_start.py reads both)
#   DEST/gateway/metrics-<UTC>.txt                   the gateway's /metrics snapshots (serving/server-job.sh
#                                                    SERVER_JOB_GATEWAY_METRICS_EVERY), when the run has them:
#                                                    tokenspeed/serving/batch_log.py gateway-workers DEST/gateway
#   DEST/load-window/{verdict,window}.json           load-window admission verdict, and its samples
#                                                    as samples.jsonl.gz (gzip -n)
#   DEST/snapshot-<name>/{verdict,window}.json       each snapshot client's gpu_admission.py window (an hour's
#                                                    snapshot-first and snapshot-last: the device's memory and
#                                                    residents at the start and end of the measurement), its
#                                                    samples as samples.jsonl.gz (gzip -n), when the run has them
#   DEST/measure/<MEASURE>/                          measurement record and admission verdict files; the
#                                                    window's admission/samples.jsonl as samples.jsonl.gz
#                                                    (gzip -n), so `gpu_admission.py rejudge` can check
#                                                    the sampler-gap rule's across-gap conditions
#   DEST/lease/                                      record *-before/after.txt, times.txt, settings.txt,
#                                                    lock-requested-utc and the gpu-lease job files; when the
#                                                    lease sampled them (board/gpu-job.sh's
#                                                    GPU_JOB_LEASE_STATUS_EVERY_S, GPU_JOB_HOST_CPU_EVERY_S),
#                                                    lease-status-during.txt, host-cpu.err and host-cpu.jsonl
#                                                    as host-cpu.jsonl.gz (gzip -n; profiling/numa_placement.py
#                                                    host-window reads it), so a traced start's host placement
#                                                    outlives the cache; with GPU_JOB_GPU_METRICS_EVERY_S,
#                                                    gpu-metrics.err and gpu-metrics.jsonl as gpu-metrics.jsonl.gz
#                                                    (gzip -n; profiling/gpu_activity.py gpu-window reads it):
#                                                    the GPUs' power, clocks and temperatures over the job;
#                                                    the record's lease-*/ directories, with
#                                                    an earlier lease's once-per-lease records when the record
#                                                    directory was queued again (board/leased-job.sh's header),
#                                                    as DEST/lease/lease-<UTC>/
# A missing required file (aggregate, run.json, measure record) fails; optional ones are reported.
#
# --failed REASON keeps a point whose client wrote no aggregate (a server crash, an aborted client, a job
# stopped before manage_server.py wrote run.json): nothing is required; the aggregate, measure record and
# run.json are kept when present, and the record directory's files always. It writes
# DEST/failed.json {"schema_version", "measure", "reason", "run_status", "missing"} (REASON as given,
# run.json's status, or "not-started" without run.json, the normally required files that were absent),
# which marks the point failed:
# reference_table.py --position lists it as a repetition that is not admissible, with the reason.
#
# --eval keeps an EvalScope point (manage_server.py's gsm8k-N clients), which has no AgentX aggregate:
# CLIENTS is a comma-separated list of the run's EvalScope clients (gsm8k-1,gsm8k-2), each of which needs
# RUN_DIR/measure/<client>/record.json and its EvalScope work directory RUN_DIR/<client>/ (else exit 1,
# nothing written). DEST/<client>/ keeps the work directory as it is (configs, logs, predictions, reports,
# reviews), DEST/measure/<client>/ the measurement and admission files (samples gzipped, as above); run.json,
# the server and client logs (client-0.stdout.log holds a smoke client's completion), the load window, the
# lease records and the EXTRA_FILEs as for an AgentX point; no aggregate or aiperf/. eval_agreement.py
# compare reads a kept repetition's reviews with --review LABEL:REP=DEST/<client>. Not with --failed.
#
# --files DEST FILE... keeps files that are no run's point (for example kernel_components.py --trace
# reductions of another request's traces): each FILE is copied into DEST under its own name, and
# DEST/SHA256SUMS written the same way. Refused (exit 2, nothing written): an existing DEST, a FILE that
# is not a regular file, two FILEs with one name, a FILE named SHA256SUMS.
set -euo pipefail
if [ "${1:-}" = --files ]; then
  [ $# -ge 3 ] || { echo "keep_point: --files needs DEST and at least one FILE" >&2; exit 2; }
  dest=$(realpath -m -- "$2"); shift 2
  [ ! -e "$dest" ] || { echo "keep_point: $dest exists" >&2; exit 2; }
  declare -A seen=()
  for f in "$@"; do
    [ -f "$f" ] || { echo "keep_point: --files $f is not a regular file" >&2; exit 2; }
    b=$(basename -- "$f")
    [ "$b" != SHA256SUMS ] || { echo "keep_point: --files $f: SHA256SUMS is written here" >&2; exit 2; }
    [ -z "${seen[$b]:-}" ] || { echo "keep_point: --files $f and ${seen[$b]} share the name $b" >&2; exit 2; }
    seen[$b]=$f
  done
  mkdir -p "$dest"
  for f in "$@"; do cp -p "$f" "$dest/"; done
  (cd "$dest" && find . -type f ! -name SHA256SUMS | LC_ALL=C sort | xargs sha256sum > SHA256SUMS)
  echo "keep_point: $(($(wc -l < "$dest/SHA256SUMS"))) files in $dest"
  exit 0
fi
evalmode=
if [ "${1:-}" = --eval ]; then evalmode=1; shift; fi
failed=
if [ "${1:-}" = --failed ]; then
  [ -z "$evalmode" ] || { echo "keep_point: --eval keeps a completed EvalScope point; not with --failed" >&2; exit 2; }
  [ $# -ge 2 ] && [ -n "$2" ] || { echo "keep_point: --failed needs a REASON" >&2; exit 2; }
  failed=$2; shift 2
fi
emit=
if [ "${1:-}" = --emit ]; then
  [ $# -ge 2 ] && [ -f "$2" ] || { echo "keep_point: --emit needs an existing FILE" >&2; exit 2; }
  emit=$2; shift 2
fi
[ $# -ge 4 ] || { sed -n '2,/^[^#]/{/^#/p}' "$0" >&2; exit 2; }  # the usage: this header
run=$1 rec=$2 measure=$3 dest=$(realpath -m -- "$4"); shift 4
[ ! -e "$dest" ] || { echo "keep_point: $dest exists" >&2; exit 2; }
# the emit record: --emit, else (no extra named *.emit.json) the one extra named emit.json
if [ -z "$emit" ]; then
  named=() plain=()
  for f in "$@"; do
    case $(basename -- "$f") in *.emit.json) named+=("$f") ;; emit.json) plain+=("$f") ;; esac
  done
  if [ ${#named[@]} -eq 0 ] && [ ${#plain[@]} -gt 1 ]; then
    echo "keep_point: ${#plain[@]} extra files are named emit.json (${plain[*]}); name the emit record with --emit FILE" >&2
    exit 2
  fi
  [ ${#named[@]} -gt 0 ] || [ ${#plain[@]} -eq 0 ] || emit=${plain[0]}
fi
emit_as=
if [ -n "$emit" ]; then
  emit_as=$(python3 - "$emit" "$(basename -- "$run")" <<'PY'
import json, os, sys
path, run_name = sys.argv[1], sys.argv[2]
try:
    doc = json.load(open(path))
except (OSError, ValueError) as exc:
    sys.exit(f"keep_point: emit record {path} is not JSON ({exc}); rejudge reads the layout from its \"config\"")
if not isinstance(doc, dict) or not isinstance(doc.get("config"), str) or not doc["config"]:
    sys.exit(f"keep_point: emit record {path} has no \"config\"; it is not the JSON manage_server.py --emit-job prints")
base = os.path.basename(path)
if base.endswith(".emit.json"):
    print(base)
else:
    job = os.path.basename(doc.get("emitted_job") or "") if isinstance(doc.get("emitted_job"), str) else ""
    job = job[:-3] if job.endswith(".sh") else job
    print(f"{job or run_name}.emit.json")
PY
) || exit 2
  for f in "$@"; do
    [ "$f" = "$emit" ] || [ "$(basename -- "$f")" != "$emit_as" ] || {
      echo "keep_point: the emit record would be kept as $emit_as, which extra file $f is named too" >&2; exit 2; }
  done
  [ "$(basename -- "$emit")" = "$emit_as" ] || echo "keep_point: keeping emit record $emit as $emit_as (gpu_admission.py point_layout() reads only *.emit.json)" >&2
else
  has_emit=
  for f in "$@"; do case $(basename -- "$f") in *.emit.json) has_emit=1 ;; esac; done
  [ -n "$has_emit" ] || echo "keep_point: warning: no emit record (*.emit.json, emit.json or --emit) kept; gpu_admission.py rejudge --kv-table will find no layout for $dest" >&2
fi
missing=()
if [ -n "$evalmode" ]; then
  IFS=, read -r -a clients <<< "$measure"
  [ ${#clients[@]} -gt 0 ] || { echo "keep_point: --eval needs CLIENTS (e.g. gsm8k-1,gsm8k-2)" >&2; exit 2; }
  required=("$run/run.json")
  for c in "${clients[@]}"; do
    [[ "$c" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "keep_point: --eval client '$c' is not a client name" >&2; exit 2; }
    required+=("$run/measure/$c/record.json")
    [ -d "$run/$c" ] || { echo "keep_point: missing $run/$c (the EvalScope work directory)" >&2; exit 1; }
  done
else
  clients=("$measure") required=("$run/$measure/$measure.json" "$run/run.json" "$run/measure/$measure/record.json")
fi
for f in "${required[@]}"; do
  [ -f "$f" ] && continue
  if [ -z "$failed" ]; then echo "keep_point: missing $f" >&2; exit 1; fi
  missing+=("${f#"$run"/}")
done
mkdir -p "$dest/aiperf" "$dest/load-window" "$dest/measure" "$dest/lease"
copy() {  # copy() SRC DESTDIR: optional file
  if [ -f "$1" ]; then cp -p "$1" "$2/"; else echo "keep_point: absent (optional) $1" >&2; fi
}
if [ -n "$evalmode" ]; then
  rmdir "$dest/aiperf"
  for c in "${clients[@]}"; do cp -a "$run/$c" "$dest/"; done
else
copy "$run/$measure/$measure.json" "$dest"
copy "$run/$measure/$measure.acceptance.json" "$dest"
for f in profile_export.jsonl server_metrics_export.json logs/aiperf.log; do copy "$run/$measure/result/aiperf_artifacts/$f" "$dest/aiperf"; done
copy "$run/$measure/result/benchmark_command.txt" "$dest/aiperf"
fi
for f in run.json server-capacity.json kv-capacity-check.json server.json job-events.log server.stdout.log server.stderr.log; do
  copy "$run/$f" "$dest"
done
for f in "$run"/client-*.stdout.log "$run"/client-*.stderr.log; do
  [ -f "$f" ] && cp -p "$f" "$dest/"
done
# the logs of the recipe's own services (its record's services[].log and service.log), when the run names any
if [ -f "$run/run.json" ]; then
  while IFS=$'\t' read -r src kept; do
    [ -n "$src" ] || continue
    if [ -f "$src" ]; then mkdir -p "$dest/services" && cp -p "$src" "$dest/services/$kept"
    else echo "keep_point: absent (optional) service log $src" >&2; fi
  done < <(python3 - "$run/run.json" <<'PY'
import json, os, sys
try:
    out = str(((json.load(open(sys.argv[1])).get("records") or {}).get("recipe_argv") or {}).get("output") or "")
except (OSError, ValueError, AttributeError):
    out = ""
record = None
for line in reversed(out.strip().splitlines()):
    try:
        record = json.loads(line)
    except ValueError:
        continue
    if isinstance(record, dict):
        break
    record = None
logs = []
if record:
    logs += [(s.get("name") or "service", s.get("log")) for s in record.get("services") or [] if isinstance(s, dict)]
    if isinstance(record.get("service"), dict):
        logs.append(("service", record["service"].get("log")))
logs = [(n, l) for n, l in logs if l]
names = [os.path.basename(l) for _, l in logs]
for (n, l), b in zip(logs, names):
    print(f"{l}\t{b if names.count(b) == 1 else n + '-' + b}")
PY
)
fi
# the OTLP sink's files (manage_server.py run --otlp-sink, OTLP_SINK_FILES): only a traced run has them
for f in otlp-traces.jsonl otlp-sink.json otlp-sink.log; do
  [ ! -f "$run/$f" ] || cp -p "$run/$f" "$dest/"
done
# the start's smoke completion and routing counters, which a start check reads: only a run with those clients has them
[ ! -f "$run/smoke/smoke.json" ] || { mkdir -p "$dest/smoke" && cp -p "$run/smoke/smoke.json" "$dest/smoke/"; }
[ ! -f "$run/routing.txt" ] || cp -p "$run/routing.txt" "$dest/"
# the gateway's /metrics snapshots (server-job.sh SERVER_JOB_GATEWAY_METRICS_EVERY; batch_log.py gateway-workers reads
# DEST/gateway): only a TokenSpeed job's run has them
if compgen -G "$run/gateway/metrics-*.txt" > /dev/null; then mkdir -p "$dest/gateway" && cp -p "$run"/gateway/metrics-*.txt "$dest/gateway/"; fi
for f in verdict.json window.json; do copy "$run/load-window/$f" "$dest/load-window"; done
keep_samples() {  # keep_samples SRC_DIR DEST_DIR: the window's samples.jsonl gzipped, when present
  if [ -f "$1/samples.jsonl" ]; then
    mkdir -p "$2" && gzip -n -c "$1/samples.jsonl" > "$2/samples.jsonl.gz"
  else echo "keep_point: absent (optional) $1/samples.jsonl" >&2; fi
}
keep_samples "$run/load-window" "$dest/load-window"
# the snapshot clients' windows (manage_server.py's kind "snapshot", e.g. an hour's snapshot-first and
# snapshot-last): only a run with those clients has them
for d in "$run"/snapshot-*/; do
  [ -d "$d" ] || continue
  s=$(basename -- "$d")
  mkdir -p "$dest/$s"
  for f in verdict.json window.json abort.json; do [ ! -f "$d/$f" ] || cp -p "$d/$f" "$dest/$s/"; done
  keep_samples "$d" "$dest/$s"
done
for m in "${clients[@]}"; do
  [ -d "$run/measure/$m" ] || continue
  (cd "$run/measure" && find "$m" -type f ! -path "$m/admission/samples.jsonl" -print0 \
    | xargs -0 -r cp -p --parents -t "$dest/measure") || { echo "keep_point: copying measure/$m failed" >&2; exit 1; }
  [ ! -d "$run/measure/$m/admission" ] || keep_samples "$run/measure/$m/admission" "$dest/measure/$m/admission"
done
for f in "$rec"/*-before.txt "$rec"/*-after.txt "$rec"/times.txt "$rec"/settings.txt "$rec"/lock-requested-utc \
         "$rec"/lease-status-during.txt "$rec"/host-cpu.err "$rec"/gpu-metrics.err; do
  [ -f "$f" ] && cp -p "$f" "$dest/lease/"
done
[ ! -f "$rec/host-cpu.jsonl" ] || gzip -n -c "$rec/host-cpu.jsonl" > "$dest/lease/host-cpu.jsonl.gz"
[ ! -f "$rec/gpu-metrics.jsonl" ] || gzip -n -c "$rec/gpu-metrics.jsonl" > "$dest/lease/gpu-metrics.jsonl.gz"
for d in "$rec"/lease-*/; do
  [ -d "$d" ] && { mkdir -p "$dest/lease/$(basename "$d")"; cp -p "$d"/* "$dest/lease/$(basename "$d")/"; }
done
for f in "$@"; do [ -n "$emit" ] && [ "$f" = "$emit" ] || cp -p "$f" "$dest/"; done
[ -z "$emit" ] || cp -p "$emit" "$dest/$emit_as"
if [ -n "$failed" ]; then
  python3 - "$dest/failed.json" "$measure" "$failed" "$dest/run.json" "${missing[@]}" <<'PY'
import json, sys
out, measure, reason, run, missing = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:]
try:
    status = json.load(open(run)).get("status")
except FileNotFoundError:
    status = "not-started"  # stopped before manage_server.py wrote run.json
except (OSError, ValueError, AttributeError):
    status = None
doc = {"schema_version": 1, "measure": measure, "reason": reason, "run_status": status, "missing": missing}
open(out, "w").write(json.dumps(doc, indent=1) + "\n")
PY
  echo "keep_point: kept as failed ($failed); absent: ${missing[*]:-none}" >&2
fi
(cd "$dest" && find . -type f ! -name SHA256SUMS | LC_ALL=C sort | xargs sha256sum > SHA256SUMS)
echo "keep_point: $(($(wc -l < "$dest/SHA256SUMS"))) files in $dest"
