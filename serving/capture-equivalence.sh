#!/usr/bin/env bash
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
# capture-equivalence.sh --compare OUT_A OUT_B [NAME... | --all-records]: compare two captures field by field (no
# TS_SRC needed). It compares every argv/*.txt record and emit/*.job of the two, or only those named:
# a NAME is argv/NAME.txt, and emit/<model>__<config> is emit/<model>__<config>.job. An argv record is
# `same` (bytes equal), `same-run` (the JSON records differ only in recipe_sha256/common_sha256, the
# digests of the recipe's scripts, so argv, env and variant are equal), `differ:<fields>` (the
# differing JSON keys; `differ:text` when either side is not a JSON object) or `only-a`/`only-b`; a job
# is `same`, `same-run` (the jobs differ only in the sha256 of their `# recipe: PATH sha256 HEX ...`
# and `# config: PATH sha256 HEX` header lines, the digests of the recipe script and the serving
# configuration, so every command the job runs is equal: a configuration edit that changes no command,
# such as its description, is same-run), `differ` (any
# other byte) or `only-a`/`only-b`; a NAME in neither capture is `missing`. A NAME out/<model>__<config>
# compares the `recipe_argv` record of emit/<model>__<config>.out (the --print-argv record
# manage_server.py resolved for that configuration: its argv, env, variant and variant_id) with the
# argv records' verdicts (`differ:text` when a side has no such record: an .out that is not UTF-8, holds no
# JSON object, or whose recipe_argv is not an object); it is compared only when named, or with --all-records
# (in place of NAMEs), which compares every argv, emit, start and out record. A NAME start/<model>__<config> compares
# start/<model>__<config>.txt (`same` or `differ`); without NAMEs every start/*.txt is compared. It prints
# `<verdict> argv/<name>.txt` or `<verdict> emit/<name>.job` per job and per named record, and per
# unnamed argv or start record unless it is `same`; the last line is `counts <verdict>=<n>...`. Exit 0 when
# every compared record is same or same-run, 1 otherwise, 2 on a usage error.
# `diff -r` of two OUT_DIRs is enough only when no recipe or common script changed between the trees: after
# such a change it flags every record of that recipe family, where --compare tells digest-only (same-run) apart.
set -euo pipefail
# The body is one function that the last line runs, so bash has read the whole file before any of it
# runs: a checkout or commit that rewrites this file while a job runs does not change that job.
main() {
if [[ "${1:-}" == --compare ]]; then
  shift
  exec python3 - "$@" <<'PY'
import json, os, re, sys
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
# an emitted job's recipe and config headers: the digests of the recipe script and the serving configuration
# are comments, the job body decides the run; only the leading comment block (the header) is masked
HEADER_DIGEST = re.compile(rb"^(# (?:recipe|config): .* sha256 )[0-9a-f]{64}(?= |$)", re.M)
def job_body(raw):
    head = re.match(rb"(?:#[^\n]*\n)*", raw).group(0)
    return HEADER_DIGEST.sub(rb"\1<sha256>", head) + raw[len(head):]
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
named_argv = [n + ".txt" for n in names if not n.startswith(("emit/", "out/", "start/"))]
starts = named_start if names else sorted(f for f in rel("start") if f.endswith(".txt"))
argv = named_argv if names else sorted(f for f in rel("argv") if f.endswith(".txt"))
jobs = named_jobs if names else sorted(f for f in rel("emit") if f.endswith(".job"))
def out_record(raw):  # the recipe_argv record of a manage_server.py --emit-job stdout (.out)
    try:  # not UTF-8, no JSON value, or a last value that is not an object: no record
        text = raw.decode()
        doc = json.loads(text[: text.rindex("}") + 1])
    except ValueError:
        return None
    record = doc.get("recipe_argv") if isinstance(doc, dict) else None
    return json.dumps(record, sort_keys=True).encode() if isinstance(record, dict) else None
counts, bad = {}, False
for sub, files in (("argv", argv), ("emit", jobs), ("out", named_out), ("start", starts)):
    for f in files:
        pa, pb = (os.path.join(a, "emit" if sub == "out" else sub, f),
                  os.path.join(b, "emit" if sub == "out" else sub, f))
        if not os.path.exists(pa) and not os.path.exists(pb):
            verdict = "missing"  # a NAME in neither capture
        elif not os.path.exists(pa) or not os.path.exists(pb):
            verdict = "only-a" if os.path.exists(pa) else "only-b"
        else:
            ra, rb = load(pa), load(pb)
            if sub == "out":
                ra, rb = out_record(ra) or b"", out_record(rb) or b""
            if sub == "out" and not (ra and rb):
                verdict = "differ:text"
            elif ra == rb:
                verdict = "same"
            elif sub == "emit":
                verdict = "same-run" if job_body(ra) == job_body(rb) else "differ"
            elif sub == "start":
                verdict = "differ"
            else:
                ja, jb = record(ra), record(rb)
                if not isinstance(ja, dict) or not isinstance(jb, dict):
                    verdict = "differ:text"
                else:
                    fields = sorted(k for k in set(ja) | set(jb) if ja.get(k) != jb.get(k))
                    verdict = "same-run" if set(fields) <= HASH_ONLY else "differ:" + ",".join(fields)
        if names or sub == "emit" or verdict != "same":
            print(f"{verdict} {sub}/{f}")
        key = verdict.split(":")[0]
        counts[key] = counts.get(key, 0) + 1
        bad |= key not in ("same", "same-run")
print("counts " + " ".join(f"{k}={v}" for k, v in sorted(counts.items())))
sys.exit(1 if bad else 0)
PY
fi
AT="$(realpath "$1")"; OUT="$2"; TS_SRC="${TS_SRC:?TS_SRC: TokenSpeed source checkout}"
TS_COMMIT="${TS_COMMIT:?TS_COMMIT: the TokenSpeed commit to require}"
mkdir -p "$OUT/argv" "$OUT/emit"
R="$AT/apps/inference_engine_benchmark/recipes"
export MODEL_PATH=/dummy/model DRAFT_MODEL_PATH=/dummy/draft SERVER_HOST=127.0.0.1 SERVER_PORT=30000
export GPU_IDS=0,1,2,3,4,5,6,7 TS_BIN=/dummy/ts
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
DS=deepseek-v4.1-flash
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
