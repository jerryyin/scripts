#!/usr/bin/env bash
# tests-job.sh [--collect-only] [--torchrun N | --gpus N] [--select EXPR] <log-dir> <tokenspeed-worktree> <test-file>...
# A GPU job: run it inside the GPU lease, e.g. `board/leased-job.sh <record-dir> tokenspeed/tests-job.sh ...`.
# pytest per file, run from <tokenspeed-worktree>/tokenspeed-kernel: each <test-file> is a path relative to
# that directory (test/amd/ops/moe/test_gluon_petit.py; ../test/runtime/test_gluon_petit_backend.py for a
# runtime test) or absolute. Before anything runs, every <test-file> (a `::node` suffix dropped) must be a file
# there: a missing one (e.g. a path relative to the TokenSpeed root) is named on stderr with this rule and the
# script exits 2 at once, writing nothing, so the lease is released within seconds.
# --gpus N: one `python3 -m pytest` on the first N leased GPUs, for a test that spawns its own ranks
# (torch.multiprocessing, e.g. tokenspeed-kernel/test/amd/gfx950/ops/test_iris_*.py); exclusive with --torchrun.
# Default: `python3 -m pytest` on the first leased GPU. --torchrun N: `torchrun -m pytest` with N ranks on the
# first N leased GPUs (a distributed test, e.g. test_gluon_petit_distributed.py at 8 or 4 ranks), on a loopback
# rendezvous that resolves no host name: `--nnodes=1 --nproc_per_node=N --rdzv-backend=c10d
# --rdzv-endpoint=127.0.0.1:<free port> --rdzv-id=tests-job-<pid> --local-addr=127.0.0.1 --rdzv-conf=is_host=true,
# join_timeout=T,read_timeout=T` (--standalone resolves the host's own name, which does not resolve on every
# host, and then held the lease idle for minutes). T is TESTS_JOB_RDZV_TIMEOUT (seconds, default 30), so a
# rendezvous that cannot form fails within about T s. The log's second line (after the imports
# line below) is `rendezvous: c10d 127.0.0.1:<port> local_addr=127.0.0.1 timeout=<T>s`.
# TESTS_JOB_MASTER_PORT=P (with --torchrun) instead runs every rank on the static rendezvous
# `--master-addr=127.0.0.1 --master-port=P`, whose store the ranks share, so the job binds port P only (a host
# whose rules give each user a port range); the log's second line is then `rendezvous: static 127.0.0.1:P`.
# The leased GPUs are the comma list HIP_VISIBLE_DEVICES that the lease passes (0,1,2,3,4,5,6,7
# when unset, so GPU 0 or 0..N-1 under the default lease); the run's HIP_VISIBLE_DEVICES is the first 1 (or
# N) of them, and fewer leased GPUs than that, or an entry that is not a GPU index, exits 2. One results.txt line
# per file: file, ranks (torchrun only), select="EXPR" (with --select), exit status, seconds, the pytest summary
# (else the log's last line); each file's output goes to <log-dir>/<file>[.npN].log. The summary is the last
# pytest summary in the log, taken by itself (`<n> passed, <n> skipped, ... in <t>s (<h:mm:ss>)`, or `no tests
# ran ...`; the last one with a duration when there is one), so under torchrun, where every rank prints its
# summary to the one log and two can run together on one line (`... in 188.07s (0:03:08)6 passed, ...`), it is
# one rank's summary with the counts pytest printed. When the ranks' summaries (durations dropped) disagree, the
# line adds ` (rank summaries differ: <A>; <B>...)` with each distinct one. A rank's summary glued after other text
# with no separator (`plugin.py:104` then `2 passed`: `plugin.py:1042 passed`) is not read (its count cannot be
# split from the text before it); the line adds ` (<n> rank summary unreadable: glued to other output)`. TESTS_JOB_TIMEOUT (seconds per file,
# default 1200; 3600 with --torchrun unless --collect-only) bounds each file. A relative <log-dir> is taken
# from the caller's directory.
# Under gpu-lease (GPU_LEASE_GRACE_FILE set) it touches the grace file every TESTS_JOB_GRACE_EVERY seconds
# (default 60) while a file's pytest runs, and never longer than that run's timeout: cold Gluon compiles
# keep every GPU at 0 % for minutes, and the lease's idle watchdog stopped whole-file runs during them.
# Before each file it runs, in the same environment and directory, `python3 -c 'import tokenspeed,
# tokenspeed_kernel; ...'` (bounded by TESTS_JOB_IMPORT_TIMEOUT, default 300 s), which prints
# `imports: <tokenspeed> <tokenspeed_kernel> <tokenspeed_kernel_amd>`: the two packages' __file__ and the third's
# origin from importlib.util.find_spec (found, not imported; `absent` when it is not importable, `namespace:<dirs>`
# for a namespace package), and writes that line (or `imports: failed rc=N: <last output>`) as the file's log's
# first line and at the end of its results.txt line after " | ", recording which TokenSpeed tree the tests
# imported (pytest's capture hides PYTHONVERBOSE). Readers split it on spaces: three paths after `imports:`.
# TREE_RULE: <tokenspeed-worktree> is only pytest's directory; the packages are whatever python3 imports, the installed
# build unless PYTHONPATH puts the worktree's python directories first (r2-ts-dense's lease 5 tested the installed
# baseline, its new tests failing against code without the change). When the imported tokenspeed is not below the
# worktree, a line on stderr names the file, the imported path and the PYTHONPATH that tests the worktree.
# --select EXPR: run (or collect) only the tests pytest's `-k EXPR` selects, in every mode.
# TESTS_JOB_WRAP="CMD [ARG...]" (space-separated words, never globbed) runs each file's pytest (or torchrun) as
# CMD ARG... <the run>, e.g. a kernel tracer's wrapper (profiling/prof.sh trace, whose rocprofv3 then traces every
# rank torchrun starts); the log's line after the rendezvous line reads `wrapper: CMD ARG...`. Unset, nothing wraps.
# pytest runs with `-r$TESTS_JOB_REPORT_CHARS` (default `s`: skip reasons). It comes after PYTEST_ADDOPTS, so
# PYTEST_ADDOPTS=-rA is overridden; set TESTS_JOB_REPORT_CHARS=A to keep the output of passing tests (a
# discriminator test that prints its numbers). SOAK_REPORT_RULE: when TESTS_JOB_REPORT_CHARS is unset and a run
# (not --collect-only) selects a graph soak, i.e. the --select expression names `graph_soak` (not after a `not`) or
# a <test-file>'s `::node` does, the default is `A`: a passing soak's captured output, each rank's end line
# (`[soak] <set> rank <r> done <s>s replays <n> calls <n> checks <n> ...`) and rank 0's progress lines, is kept in
# the file's log (`-rs` drops it: a passing soak's log holds only pytest's dots). Other selections keep `s`.
# Such a run also passes `-s`, so each `[soak]` line reaches the log as it prints: a soak the file's timeout or the
# lease stops keeps its progress and diagnostic lines, which pytest's capture would have dropped (dsv41-mi355-dep8-top3
# round 0006: two stopped soaks of r6-petit3 left no `[soak]` line). TESTS_JOB_REPORT_CHARS set turns both off.
# A SIGTERM or SIGINT (the lease stopping the job) is passed to the running pytest; its results.txt line
# then ends with "stopped by SIG<name>" and the log's last line, and the script exits 143 (TERM) or 130.
# No process a file's pytest started outlives that file: pytest runs under a small python3 reaper (in this
# file) that makes itself a child subreaper (prctl PR_SET_CHILD_SUBREAPER), so every descendant whose parent
# exits is re-parented to it rather than to init, including one that called setsid (TokenSpeed's WireDriver
# starts its engine with start_new_session=True; a stopped pytest left that engine and its schedulers on the
# GPUs after the lease was released). When pytest has exited (passed, failed, timed out or stopped), the
# reaper sends SIGTERM to every process left below it, waits TESTS_JOB_REAP_GRACE seconds (default 10), sends
# SIGKILL to the rest and reaps them, then exits with pytest's status; a pytest still running
# TESTS_JOB_REAP_GRACE seconds after a SIGTERM/SIGINT gets SIGKILL with all of its descendants. If this script
# itself is killed, the reaper gets SIGTERM (PR_SET_PDEATHSIG) and stops everything below it the same way.
# Otherwise it exits 1 when any file's pytest (or collection) exited non-zero, else 0 (2 on a usage error).
# --collect-only: only collect each file's test IDs (to compare a refactor's tests at base and head), with `python3 -m pytest --collect-only` (TokenSpeed's import
# needs a GPU, so run it under the lease like any other mode), as one process on the first leased GPU; with
# --torchrun N it sets WORLD_SIZE=N RANK=0 LOCAL_RANK=0, for module-level parametrization by world size, and
# needs one leased GPU, not N (with --gpus N it sees the first N leased GPUs, as that run does).
# It writes the IDs to
# <log-dir>/<file>[.wsN].ids (the output to <file>[.wsN].collect.log) and one results.txt line per file:
# file, ws=N (with --torchrun), collect, exit status, seconds, ids=<count> sha256=<of the .ids file>.
set -uo pipefail
# The body is one function that the last line runs, so bash has read the whole file before any of it
# runs: a checkout or commit that rewrites this file while a job runs does not change that job.
main() {
np=0; ngpus=0; collect=0; select=""; master_port=""
usage="usage: tests-job.sh [--collect-only] [--torchrun N | --gpus N] [--select EXPR] <log-dir> <tokenspeed-worktree> <test-file>..."
while [ $# -gt 0 ]; do
  case $1 in
    --torchrun) np=${2:-}; shift 2 || shift
      [[ "$np" =~ ^[1-9][0-9]*$ ]] || { echo "tests-job.sh: --torchrun needs a rank count, got '$np'" >&2; exit 2; } ;;
    --gpus) ngpus=${2:-}; shift 2 || shift
      [[ "$ngpus" =~ ^[1-9][0-9]*$ ]] || { echo "tests-job.sh: --gpus needs a GPU count, got '$ngpus'" >&2; exit 2; } ;;
    --collect-only) collect=1; shift ;;
    --select) [ $# -ge 2 ] && [ -n "$2" ] || { echo "tests-job.sh: --select needs a pytest -k expression" >&2; exit 2; }
      select=$2; shift 2 ;;
    --*) echo "tests-job.sh: unknown option $1; $usage" >&2; exit 2 ;;
    *) break ;;
  esac
done
[ $# -ge 3 ] || { echo "$usage" >&2; exit 2; }
[ "$np" -gt 0 ] && [ "$ngpus" -gt 0 ] && { echo "tests-job.sh: --torchrun and --gpus are exclusive; $usage" >&2; exit 2; }
report=${TESTS_JOB_REPORT_CHARS:-s}
[[ "$report" =~ ^[A-Za-z]+$ ]] || { echo "tests-job.sh: TESTS_JOB_REPORT_CHARS='$report' is not a set of pytest -r characters" >&2; exit 2; }
reap_grace=${TESTS_JOB_REAP_GRACE:-10}
[[ "$reap_grace" =~ ^[0-9]+(\.[0-9]+)?$ ]] || { echo "tests-job.sh: TESTS_JOB_REAP_GRACE='$reap_grace' is not a number of seconds" >&2; exit 2; }
# the first 1 (or N) of the leased GPUs; an unset HIP_VISIBLE_DEVICES is the default all-eight lease;
# --collect-only --torchrun N collects in one process on the first one
need=$(( collect == 0 && np > 0 ? np : (ngpus > 0 ? ngpus : 1) )); leased_list=${HIP_VISIBLE_DEVICES-0,1,2,3,4,5,6,7}
IFS=, read -r -a leased <<<"$leased_list"
for g in "${leased[@]}"; do
  [[ "$g" =~ ^[0-9]+$ ]] || { echo "tests-job.sh: HIP_VISIBLE_DEVICES='$leased_list' is not a comma list of GPU indices" >&2; exit 2; }
done
[ "${#leased[@]}" -ge "$need" ] || { echo "tests-job.sh: needs $need GPU(s), but HIP_VISIBLE_DEVICES='$leased_list' leases ${#leased[@]}" >&2; exit 2; }
HIP_VISIBLE_DEVICES=$(IFS=,; echo "${leased[*]:0:need}")
export HIP_VISIBLE_DEVICES
logd=$1; ts=$2; shift 2
tsroot=$(cd "$ts" 2>/dev/null && pwd -P) || tsroot=$ts
# SOAK_REPORT_RULE (header): a graph soak's selection keeps its passing output by default, and its lines as they print
soak_capture=()
if [ -z "${TESTS_JOB_REPORT_CHARS:-}" ] && [ "$collect" = 0 ]; then
  soak=0
  if [[ "$select" == *graph_soak* ]] && ! [[ "$select" =~ (^|[^A-Za-z0-9_])not[[:space:]]*\(?[[:space:]]*[A-Za-z0-9_]*graph_soak ]]; then soak=1; fi
  for f in "$@"; do [[ "$f" == *::*graph_soak* ]] && soak=1; done
  [ "$soak" = 0 ] || { report=A; soak_capture=(-s); }
fi
# every test file exists relative to <tokenspeed-worktree>/tokenspeed-kernel (or is absolute) before any runs
missing=0
for f in "$@"; do
  p=${f%%::*}; [[ "$p" == /* ]] || p="$ts/tokenspeed-kernel/$p"
  [ -f "$p" ] || { echo "tests-job.sh: test file '$f' not found at $p: each <test-file> is relative to <tokenspeed-worktree>/tokenspeed-kernel (test/amd/ops/moe/test_gluon_petit.py; ../test/runtime/test_gluon_petit_backend.py) or absolute" >&2; missing=1; }
done
[ "$missing" = 0 ] || exit 2
mkdir -p "$logd"; logd=$(cd "$logd" && pwd)
export PYTHONDONTWRITEBYTECODE=1
run=(python3 -m pytest); tag=""; ranks=""; limit=${TESTS_JOB_TIMEOUT:-1200}
if [ "$collect" = 1 ]; then
  if [ "$np" -gt 0 ]; then export WORLD_SIZE=$np RANK=0 LOCAL_RANK=0; tag=".ws$np"; ranks=" ws=$np"; fi
  run+=(--collect-only); tag="$tag.collect"; ranks="$ranks collect"
elif [ "$np" -gt 0 ]; then
  rdzv_t=${TESTS_JOB_RDZV_TIMEOUT:-30}
  [[ "$rdzv_t" =~ ^[1-9][0-9]*$ ]] || { echo "tests-job.sh: TESTS_JOB_RDZV_TIMEOUT='$rdzv_t' is not a positive number of seconds" >&2; exit 2; }
  master_port=${TESTS_JOB_MASTER_PORT:-}
  if [ -n "$master_port" ]; then
    [[ "$master_port" =~ ^[1-9][0-9]*$ ]] && [ "$master_port" -le 65535 ] || { echo "tests-job.sh: TESTS_JOB_MASTER_PORT='$master_port' is not a port number" >&2; exit 2; }
    run=(torchrun --nnodes=1 "--nproc_per_node=$np" --master-addr=127.0.0.1 "--master-port=$master_port" -m pytest)
  else
    run=(torchrun --nnodes=1 "--nproc_per_node=$np" --rdzv-backend=c10d RDZV_ENDPOINT "--rdzv-id=tests-job-$$"
         --local-addr=127.0.0.1 "--rdzv-conf=is_host=true,join_timeout=$rdzv_t,read_timeout=$rdzv_t" -m pytest)
  fi
  tag=".np$np"; ranks=" np=$np"; limit=${TESTS_JOB_TIMEOUT:-3600}
elif [ "$ngpus" -gt 0 ]; then
  # one pytest process on the first N leased GPUs; the test spawns its own ranks
  tag=".gpus$ngpus"; ranks=" gpus=$ngpus"
fi
sel=(); seltag=""
if [ -n "$select" ]; then sel=(-k "$select"); seltag=" select=\"$select\""; fi
# a free loopback port for each torchrun's rendezvous store (the agent binds it again at once)
free_port() { python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1]); s.close()'; }
# python3 -c "$reaper" GRACE CMD...: runs CMD as a child subreaper's child, then stops every process left below it
# (see the header). A setsid'd grandchild keeps its parent until that parent exits and is then re-parented to
# the nearest subreaper: this process, so the tree below it holds all of them; a walk of /proc after the fact
# could not find one already re-parented to init, and a process group or session misses one that left them.
reaper='
import ctypes, os, signal, sys, time
grace, argv = float(sys.argv[1]), sys.argv[2:]
libc = ctypes.CDLL(None, use_errno=True)
if libc.prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
    print("tests-job.sh: PR_SET_CHILD_SUBREAPER failed (errno %d); orphans of pytest are not caught" % ctypes.get_errno(), file=sys.stderr)
libc.prctl(1, signal.SIGTERM, 0, 0, 0)  # PR_SET_PDEATHSIG: tests-job.sh killed, stop what is below
sigs = {signal.SIGTERM, signal.SIGINT}
signal.pthread_sigmask(signal.SIG_BLOCK, sigs)
if os.getppid() == 1:
    sys.exit(143)
pid = os.fork()
if pid == 0:
    for s in sigs:
        signal.signal(s, signal.SIG_DFL)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, sigs)
    try:
        os.execvp(argv[0], argv)
    except OSError as e:
        print("tests-job.sh: cannot run %s: %s" % (argv[0], e), file=sys.stderr)
    os._exit(127)
got, status = [], None
def on_signal(sig, frame):
    got.append(sig)
    if status is None:
        try:
            os.kill(pid, sig)
        except ProcessLookupError:
            pass
for s in sigs:
    signal.signal(s, on_signal)
signal.pthread_sigmask(signal.SIG_UNBLOCK, sigs)
def below():  # every live process in the tree below this one
    kids = {}
    for d in os.listdir("/proc"):
        if d.isdigit():
            try:
                with open("/proc/%s/stat" % d) as f:
                    st = f.read().rsplit(")", 1)[1].split()
            except OSError:
                continue
            if st[0] != "Z":
                kids.setdefault(int(st[1]), []).append(int(d))
    out, todo = [], [os.getpid()]
    while todo:
        for k in kids.get(todo.pop(), []):
            out.append(k); todo.append(k)
    return out
def send(pids, sig):
    for p in pids:
        try:
            os.kill(p, sig)
        except ProcessLookupError:
            pass
def reap():
    global status
    while True:
        try:
            w, st = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return
        if w == 0:
            return
        if w == pid:
            status = st
deadline = None
while status is None:
    if got and deadline is None:
        deadline = time.monotonic() + grace
    if deadline is not None and time.monotonic() > deadline:
        send([pid] + below(), signal.SIGKILL)
    reap()
    if status is None:
        time.sleep(0.1)
left = below()
if left:
    send(left, signal.SIGTERM)
    t0 = time.monotonic()
    while True:
        reap(); left = below()
        if not left:
            break
        if time.monotonic() > t0 + grace:
            send(left, signal.SIGKILL)
        if time.monotonic() > t0 + grace + 30:
            print("tests-job.sh: still alive after SIGKILL: %s" % left, file=sys.stderr)
            break
        time.sleep(0.1)
reap()
sys.exit(os.WEXITSTATUS(status) if os.WIFEXITED(status) else 128 + os.WTERMSIG(status))
'
grace=${GPU_LEASE_GRACE_FILE:-}
every=${TESTS_JOB_GRACE_EVERY:-60}
child=""; stopped=""; failed=0
on_signal() { stopped=$1; if [ -n "$child" ]; then kill -"$1" "$child" 2>/dev/null || true; fi; }
# wait for $child until it has exited (a trapped signal returns from wait early); its status in $wrc
wait_child() { wrc=0; wait "$child" || wrc=$?; while kill -0 "$child" 2>/dev/null; do wrc=0; wait "$child" || wrc=$?; done; child=""; }
# the last non-blank line of stdin, carriage returns read as line ends (progress bars)
last_line() { tr '\r' '\n' | grep -av '^[[:space:]]*$' | tail -1; }
# every pytest summary in a log, one per line, even when two ranks' summaries share a line. A summary starts a line or
# follows a blank, "=", ")", "]", "%" or a duration's "<digit>s" (another rank's summary or progress glued before it),
# never a ", " inside a summary. Accept torchrun --tee's "[defaultN]:" only at line start and drop it with \K.
# A count glued to other text (one rank's "plugin.py:104" and another's "2 passed" read "plugin.py:1042 passed") is
# not a summary: the digits cannot be split, so it is counted by unreadable() instead of misread.
outcome='[0-9]+ (subtests? )?(passed|failed|errors?|skipped|deselected|xfailed|xpassed|warnings?|rerun)'
summary_re="($outcome(, $outcome)*|no tests ran)( in [0-9]+(\.[0-9]+)?s( \([0-9]+:[0-9]{2}:[0-9]{2}\))?)?"
summaries() { grep -aoP "(?<!, )(?:(?<![^\s=)\]%])|(?<=[0-9]s)|^\[default[0-9]+\]:\K)$summary_re" "$1"; }
# timed summary-like matches glued to other text (any match minus the anchored ones)
unreadable() { echo $(( $(grep -aoE "$summary_re" "$1" | grep -ac ' in ') - $(summaries "$1" | grep -ac ' in ') )); }
trap 'on_signal TERM' TERM
trap 'on_signal INT' INT
cd "$ts/tokenspeed-kernel"
for f in "$@"; do
  log="$logd/$(basename "$f" .py)$tag.log"
  s=$(date +%s); argv=("${run[@]}"); : > "$log"
  timeout "${TESTS_JOB_IMPORT_TIMEOUT:-300}" python3 -c 'import tokenspeed, tokenspeed_kernel; import importlib.util; amd = importlib.util.find_spec("tokenspeed_kernel_amd"); print("imports:", tokenspeed.__file__, tokenspeed_kernel.__file__, "absent" if amd is None else amd.origin or "namespace:" + ",".join(amd.submodule_search_locations or []))' > "$log.imports" 2>&1 <&0 &
  child=$!; wait_child; irc=$wrc
  imports=$(grep -a '^imports: ' "$log.imports" | tail -1)
  if [ "$irc" -ne 0 ] || [ -z "$imports" ]; then
    imports="imports: failed rc=$irc: $(last_line < "$log.imports")"
  fi
  rm -f "$log.imports"; echo "$imports" >> "$log"
  read -r _ tsfile _ <<<"$imports"  # TREE_RULE (header): which tree the tests import, said on stderr when not <ts>'s
  case $tsfile in
    failed|"$tsroot"/*) ;;
    *) echo "tests-job.sh: $f imports tokenspeed from $tsfile, not from $ts (TREE_RULE: put $tsroot/python:$tsroot/tokenspeed-kernel/python:$tsroot/tokenspeed-kernel-amd/python first on PYTHONPATH to test this worktree)" >&2;;
  esac
  if [ "$np" -gt 0 ] && [ "$collect" = 0 ] && [ -n "$master_port" ]; then
    echo "rendezvous: static 127.0.0.1:$master_port" >> "$log"
  elif [ "$np" -gt 0 ] && [ "$collect" = 0 ]; then
    port=$(free_port) || { echo "tests-job.sh: no free loopback port" >&2; exit 2; }
    for i in "${!argv[@]}"; do [ "${argv[$i]}" = RDZV_ENDPOINT ] && argv[$i]="--rdzv-endpoint=127.0.0.1:$port"; done
    echo "rendezvous: c10d 127.0.0.1:$port local_addr=127.0.0.1 timeout=${rdzv_t}s" >> "$log"
  fi
  if [ -n "${TESTS_JOB_WRAP:-}" ]; then  # a wrapper command before the run (e.g. a kernel tracer)
    read -r -a wrap <<<"$TESTS_JOB_WRAP"; argv=("${wrap[@]}" "${argv[@]}")
    echo "wrapper: ${wrap[*]}" >> "$log"
  fi
  if [ -n "$stopped" ]; then true & else  # stopped during the import: run no pytest
    python3 -c "$reaper" "$reap_grace" timeout "$limit" "${argv[@]}" -q -p no:cacheprovider "-r$report" "${soak_capture[@]}" "${sel[@]}" "$f" >> "$log" 2>&1 <&0 &
  fi
  child=$!
  refresher=""
  if [ -n "$grace" ]; then
    ( trap 'kill "$nap" 2>/dev/null; exit 0' TERM
      while :; do touch "$grace"; sleep "$every" & nap=$!; wait "$nap"; done ) &
    refresher=$!
  fi
  wait_child; rc=$wrc
  if [ -n "$refresher" ]; then kill "$refresher" 2>/dev/null || true; wait "$refresher" 2>/dev/null || true; fi
  if [ -n "$stopped" ]; then
    last=$(tail -c 2000 "$log" | last_line)
    summary="stopped by SIG$stopped; last output: $last"
  elif [ "$collect" = 1 ]; then
    ids="${log%.collect.log}.ids"
    grep -a '::' "$log" | sed 's/[[:space:]]*$//' > "$ids" || true
    summary="ids=$(wc -l < "$ids") sha256=$(sha256sum "$ids" | cut -d' ' -f1)"
  else  # the last pytest summary with a duration (else the last one); under torchrun, do the ranks agree
    timed=$(summaries "$log" | grep -a ' in ')
    summary=$(if [ -n "$timed" ]; then tail -1 <<<"$timed"; else summaries "$log" | tail -1; fi)
    if [ "$np" -gt 0 ] && [ -n "$timed" ]; then
      counts=$(sed -E 's/ in [0-9.]+s.*$//' <<<"$timed" | LC_ALL=C sort -u)
      [ "$(wc -l <<<"$counts")" -le 1 ] || summary="$summary (rank summaries differ: $(paste -sd';' <<<"$counts" | sed 's/;/; /g'))"
    fi
    if [ "$np" -gt 0 ] && glued=$(unreadable "$log") && [ "$glued" -gt 0 ]; then
      summary="$summary ($glued rank summary unreadable: glued to other output)"
    fi
  fi
  echo "$f$ranks$seltag rc=$rc $(( $(date +%s) - s ))s ${summary:-$(tail -1 "$log")} | $imports" | tee -a "$logd/results.txt"
  if [ "$stopped" = TERM ]; then exit 143; elif [ "$stopped" = INT ]; then exit 130; fi
  [ "$rc" -eq 0 ] || failed=1
done
exit "$failed"
}
main "$@"; exit
