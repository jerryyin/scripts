# testing/ — maintaining this toolkit's tests

Tools for changing the toolkit without changing what it does: run a tree's owner tests per file, so a base tree's
counts can be compared with a head tree's, and find which fixture files the tests read, so fixtures no test reads
can be cut. They run no GPU work and need no device. A project's own test runner stays with that project (for
example `tokenspeed/cpu-tests/run_cpu_tests.sh` for TokenSpeed's tests).

| Path | Job |
| --- | --- |
| `run_owner_tests.sh` | `run_owner_tests.sh TREE OUTDIR` runs the serving owner tests of TREE (a clone of this toolkit at one commit: `serving/test_*.py`, `serving/test_*.sh`, `tokenspeed/serving/test_*.py`, `tokenspeed/serving/test_*.sh`, `tokenspeed/test_install.py`, `tokenspeed/test_*.sh`, `tokenspeed/serving/{sustained,correctness}/test_*.py` each followed by its directory's `test_*.sh`, in that order, or the TREE-relative globs given after OUTDIR instead, quoted, e.g. `'tokenspeed/step-timing/test_*.py'` for another owner's tests), one run per file from its directory (a `test_*.sh` with `bash FILE`, any other file with `pytest -q`), and prints `PATH: <the run's last output line>` per file (a bash test's `FAIL:` message when it fails; `PATH: no tests collected (pytest exit 5)` for a file pytest collects no test from, instead of its last line such as `1 warning`, and when that file has a top-level `if __name__ == "__main__":` it is then run as `python3 FILE`, the line ending `; as a script, exit N: <its last line>`); each file's whole output is in `OUTDIR/<PATH with / as _>.log`. `AMD_TRACKING_ROOT` and `INFERENCEX_E2E` are required, with no default, when a selected file needs them (`INPUTS_RULE`: a file of the serving owners' list, or one that reads either: `os.environ[...]`, `os.environ.get`, `os.getenv`, `in os.environ`, `$VAR` or `${VAR`, not a mention in a fixture string; e.g. `'tokenspeed/step-timing/test_*.py'` runs without them); a set `AMD_TRACKING_ROOT` must be a git checkout, and is also exported as `AMD_TRACKING_TREE` (unless that is set), which `serving/test_reference_table.py`'s rejudge tests read. `amd-smi` and `rocm-smi` stubs under `OUTDIR/stub-bin`, first on `PATH`, keep every test from querying the GPUs; their calls are in `OUTDIR/smi-calls.log`. `OWNER_TESTS_PORT_RANGE=LO-HI` puts `portshim/sitecustomize.py` (beside this script) first on the tests' `PYTHONPATH`: a bind to port 0 takes a free port of the block, a fixed bind outside it is logged to `OUTDIR/port-binds.log`, so a campaign's port block holds for owner tests; a process in another network namespace (a test's `unshare -rn` job) binds no host port, and its binds are neither moved nor logged. Tests: `test_run_owner_tests.py` |
| `portshim/sitecustomize.py` | Loaded only through `run_owner_tests.sh`'s `OWNER_TESTS_PORT_RANGE` (`PORT_SHIM_RANGE`, `PORT_SHIM_LOG`): Python port-0 binds into a port block, fixed binds outside it logged; then runs the sitecustomize it shadows (the CPU platform stand-in's, or the interpreter's). Tests: `test_run_owner_tests.py` |
| `base_head.sh` | `base_head.sh SRC BASE HEAD OUT -- COMMAND [ARG...]` runs COMMAND on a detached clone of the repository SRC at BASE, then at HEAD, both at the one path `OUT/tree` in turn (its siblings `OUT/tree.*` removed before each side), with `BASE_HEAD_SIDE`, `BASE_HEAD_COMMIT`, `BASE_HEAD_TREE` and `BASE_HEAD_OUT` (`OUT/base` or `OUT/head`) set; each side's stdout, stderr and exit status are kept as `OUT/<side>.{out,err,rc}`, so a tool whose output names its tree's path gives byte-comparable outputs for the two commits. Refused when `OUT/base` or `OUT/head` exists. Tests: `test_base_head.py` |
| `record_tool_runs.py` | `record_tool_runs.py record --tool NAME... TESTS_DIR OUT.jsonl [TEST_FILE...]` runs a tree's unittest files in one process with `subprocess.run` wrapped and writes each call of a named tool the tests make (test id, index, dry run or not, status, argv, stdout, stderr; the run's paths, clock times, pids (a `pid=`/`pgid=` value, the number after `pid` or `pgid`, and any word equal to a process id the tests started: `PID_RULE`) and the stand-ins' commits masked); `record_tool_runs.py compare [--added-only REGEX]... [--mask REGEX]... BASE.jsonl HEAD.jsonl` counts per tool the calls identical at both trees and names the others (with `--added-only`, a call whose head output is the base's with only inserted lines matching a REGEX counts as `added=`, e.g. a new variant's line; with `--mask`, one equal once every match of a REGEX is `<MASK>` on both sides counts as `masked=`, e.g. an argparse usage block a new option rewraps or a traceback's line numbers: `MASK_RULE`): a consolidation's proof that every dry run and call its tests make is unchanged (record each side by `base_head.sh`, below). Tests: `test_record_tool_runs.py` |
| `compare_counts.py` | `compare_counts.py BASE.txt HEAD.txt` puts a base and a head tree's per-file test outputs side by side, either runner's: `run_owner_tests.sh`'s `PATH: <last line>` or `tokenspeed/cpu-tests/run_cpu_tests.sh`'s `[SWITCH] PATH: <summary>`. Per line, durations masked, it compares the counts (passed, failed, skipped, errors, xfailed, deselected), the subtests and the failing node IDs, or the text of a line with no count (a bash test's), and prints a Markdown row with `same` or `DIFFERENT` and `N of M lines with the same counts and the same failing node IDs`; exit 1 when a line differs. Tests: `test_compare_counts.py` |
| `cut_window_samples.py` | `cut_window_samples.py WINDOW_DIR INDICES` keeps the comma-separated 0-based lines of an admission window fixture's `samples.jsonl.gz`, byte for byte and in that order, rewritten with gzip mtime 0, so a fixture shrinks to the samples its tests pin; `--plain` (or a window holding a plain `samples.jsonl`) writes `samples.jsonl` and leaves no `.gz`, for a repository whose storage policy tracks no compressed file. Tests: `test_cut_window_samples.py` |
| `dead_defs.py` | `dead_defs.py FILE... [--tests DIR]` lists each module-level function, class and assigned name of the FILEs that no code of them or of DIR's `test_*.py` names (strings and comments do not count): leads for a consolidation's review, not verdicts. Tests: `test_dead_defs.py` |
| `fixture_audit.sh` | `fixture_audit.sh [--unread DIR]... LOG -- COMMAND [ARG...]` runs COMMAND with the audit hook `fixture-audit/sitecustomize.py` first on `PYTHONPATH` and `FIXTURE_AUDIT_LOG=LOG`: every Python process it starts appends each opened path containing `fixtures` to LOG. A test that checks a child's whole `PYTHONPATH` must allow for the caller's, the hook's directory under the audit. It prints the count of distinct files read and, per `--unread DIR`, each file under DIR no process read and the read/unread counts; exit status COMMAND's. Tests: `test_fixture_audit.py` |

Compare a base and a head tree's counts (the durations differ from run to run; the counts must not):

```bash
testing/run_owner_tests.sh "$BASE_TREE" out-base > base.txt
testing/run_owner_tests.sh "$HEAD_TREE" out-head > head.txt
diff <(sed -E 's/ in [0-9.]+s( \([0-9:]+\))?$//' base.txt) <(sed -E 's/ in [0-9.]+s( \([0-9:]+\))?$//' head.txt)
```

or, a row per file with its counts, `testing/compare_counts.py base.txt head.txt` (also for two
`run_cpu_tests.sh` outputs).

The same comparison from the repository itself, each commit a detached clone at one path in turn:

```bash
testing/base_head.sh "$TK_REPO" "$BASE" "$HEAD" out -- \
  bash -c 'testing/run_owner_tests.sh "$BASE_HEAD_TREE" "$BASE_HEAD_OUT/logs"'
```

(`out/base.out` and `out/head.out` are the two lists; run from the toolkit, so `testing/run_owner_tests.sh` is this
checkout's.)

Another owner's tests, the same way (a change to `tokenspeed/step-timing/` and `numerics/`):

```bash
testing/run_owner_tests.sh "$BASE_TREE" out-base 'tokenspeed/step-timing/test_*.py' 'numerics/test_*.py' > base.txt
```

Every call of a tool that another repository's tests make (here the campaign tools' `bench-lease.py`), recorded at
each commit and compared call by call:

```bash
export TOOLS_DIR=investigations/<campaign>/tools  # the tests' directory in REPO
testing/base_head.sh "$REPO" "$BASE" "$HEAD" rec -- bash -c 'python3 testing/record_tool_runs.py record \
  --tool bench-lease.py "$BASE_HEAD_TREE/$TOOLS_DIR" "$BASE_HEAD_OUT/calls.jsonl" test_bench_lease.py'
python3 testing/record_tool_runs.py compare rec/base/calls.jsonl rec/head/calls.jsonl
```

Before removing or renaming a file, option, default or output field, find the callers outside this toolkit: the
investigations' tools of triton-investigations call it by path and option, e.g. for `decode_floor.py`'s
`--mhc-hidden`:

```bash
git -C "$TI" grep -n -E -e '--mhc-(rows|scan|hidden)' "$REV" -- 'investigations/*/tools/*'
```

The pathspec needs its trailing `*`: `'investigations/*/tools/'` matches no file, so the search finds no caller
and reads as "none". (`dead_defs.py` answers the opposite question, a definition no code of the given files names;
a name it lists may still have a caller here.)

List the fixtures of `serving/fixtures/` that the GPU admission tests never read:

```bash
cd serving && ../testing/fixture_audit.sh --unread fixtures "$OUT/audit.log" -- \
  python3 -m pytest -q -p no:cacheprovider test_gpu_admission*.py
```

Tests: `cd testing && python3 -m pytest -q -p no:cacheprovider test_run_owner_tests.py test_fixture_audit.py test_cut_window_samples.py test_dead_defs.py test_base_head.py test_record_tool_runs.py test_compare_counts.py`.
