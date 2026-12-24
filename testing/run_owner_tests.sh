#!/usr/bin/env bash
# run_owner_tests.sh TREE OUTDIR [GLOB...]
# Run the serving owner tests of TREE (a clone of this toolkit at one commit), one per file from the file's
# directory: a test_*.sh with `bash FILE`, any other file with pytest; and print one line per file,
# "PATH: <the last line of its output>", so a base tree's counts can be compared with a head tree's. The files,
# in this order, are the TREE-relative globs
#   serving/test_*.py serving/test_*.sh tokenspeed/serving/test_*.py tokenspeed/serving/test_*.sh
#   tokenspeed/test_install.py tokenspeed/test_*.sh tokenspeed/serving/sustained/test_*.py
#   tokenspeed/serving/sustained/test_*.sh tokenspeed/serving/correctness/test_*.py
#   tokenspeed/serving/correctness/test_*.sh
# or, when given, GLOB... instead (TREE-relative, quoted so that TREE expands them, e.g.
# 'tokenspeed/step-timing/test_*.py': another owner's tests, run the same way). C collation; a pattern that
# matches no file is skipped.
# Required environment, no default, when a selected file needs it (INPUTS_RULE: a file the default list above
# matches, or one that reads AMD_TRACKING_ROOT or INFERENCEX_E2E (below); checked after the globs are expanded, before
# anything is written): AMD_TRACKING_ROOT (an amd-tracking git checkout, serving/'s ports read it and record its
# `git rev-parse HEAD`, so a `git archive` extract fails their tests: refused, exit 2, whenever it is set) and
# INFERENCEX_E2E (InferenceX's inferencex-e2e directory, serving/test_agentx_probe.py reads it). Globs whose files
# need neither (e.g. 'tokenspeed/step-timing/test_*.py') run without them; an unset one is then not exported.
# AMD_TRACKING_TREE (serving/test_reference_table.py's rejudge tests skip without it) is exported as AMD_TRACKING_ROOT
# when AMD_TRACKING_ROOT is set and it is not, so an owner run covers those tests (dsv41-mi355-c256-1024-vs-vllm-atom
# r1-tk-promote: 94 passed, 4 skipped, against 98 passed with it).
# Each run (pytest -q -p no:cacheprovider, or bash; PYTHONDONTWRITEBYTECODE=1, timeout 1200 s) writes its whole
# output, stdout and stderr, to OUTDIR/<PATH with "/" as "_">.log (a bash test's FAIL message is its last line).
# A pytest file of which pytest collects no test (exit 5, whose last line, e.g. "1 warning", would read as a pass)
# prints "PATH: no tests collected (pytest exit 5)"; when its source has a top-level `if __name__ == "__main__":`
# (a script that checks when run), it is then run as `python3 FILE` from its directory, its output appended to the
# same log, and the line is "PATH: no tests collected (pytest exit 5); as a script, exit N: <its last line>".
# No test queries the GPUs: OUTDIR/stub-bin, first on PATH, holds amd-smi and rocm-smi stubs that append their
# call to OUTDIR/smi-calls.log, say so on stderr and exit 1.
# OWNER_TESTS_PORT_RANGE=LO-HI (optional; unset, nothing of it): the tests' Python processes load this script's
# portshim/sitecustomize.py (first on PYTHONPATH), so a bind to port 0 takes a free port of LO-HI instead of the
# kernel's ephemeral range, and a bind to a fixed port outside it is appended to OUTDIR/port-binds.log (pid,
# address): a campaign's port block holds for every owner-test run (dsv41-mi355-dep8-feature-ablation r2-tk-fix3,
# where unshare -n was not permitted). A process in a network namespace other than this script's (a test's
# `unshare -rn` job) binds no host port: the shim neither moves nor logs its binds. Exit 2 on a range that is not
# LO-HI, 1 <= LO <= HI <= 65535.
# Exit 0 once every file ran (a failing file is a line, not the exit status); 2 on a usage error.
set -euo pipefail
[[ $# -ge 2 ]] || { sed -n '2,/^set -euo pipefail$/p' "$0" | sed '$d' >&2; exit 2; }
export LC_ALL=C  # C collation of the globs' files
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)  # before the cd into TREE: a relative script path
TREE=$(cd "$1" && pwd)
case $2 in /*) OUT=$2 ;; *) OUT=$PWD/$2 ;; esac
serving_patterns=('serving/test_*.py' 'serving/test_*.sh' 'tokenspeed/serving/test_*.py' 'tokenspeed/serving/test_*.sh'
          'tokenspeed/test_install.py' 'tokenspeed/test_*.sh'
          'tokenspeed/serving/sustained/test_*.py' 'tokenspeed/serving/sustained/test_*.sh'
          'tokenspeed/serving/correctness/test_*.py' 'tokenspeed/serving/correctness/test_*.sh')
patterns=("${serving_patterns[@]}")
if (( $# > 2 )); then
  patterns=("${@:3}")
fi
cd "$TREE"
files=()
for pattern in "${patterns[@]}"; do
  for f in $pattern; do
    [[ -f $f ]] && files+=("$f")
  done
done
# INPUTS_RULE: the two inputs are required when a selected file is one of the default list's or reads either
# variable: os.environ[...], os.environ.get(...), os.getenv(...), `"VAR" in os.environ`, $VAR or ${VAR...}. A mention
# elsewhere (a recorded call's env in a fixture string, a docstring) does not count (dsv41-mi355-dep8-token-time
# r5-ct-trace: the campaign tools' test_probe_pair.py names AMD_TRACKING_ROOT only in recorded calls).
INPUT_VAR='(AMD_TRACKING_ROOT|INFERENCEX_E2E)'
INPUT_READ="environ(\.get)?[[:space:]]*[[(][[:space:]]*['\"]$INPUT_VAR['\"]|getenv[[:space:]]*\([[:space:]]*['\"]$INPUT_VAR['\"]"
INPUT_READ+="|['\"]$INPUT_VAR['\"][[:space:]]+(not[[:space:]]+)?in[[:space:]]+(os\.)?environ|\\\$\{?$INPUT_VAR([^A-Za-z0-9_]|\$)"
needs=
for f in ${files[@]+"${files[@]}"}; do
  for p in "${serving_patterns[@]}"; do
    # shellcheck disable=SC2053
    [[ $f == $p ]] && { needs="$f (the serving owners' list)"; break 2; }
  done
  grep -qE "$INPUT_READ" "$f" && { needs="$f (reads AMD_TRACKING_ROOT or INFERENCEX_E2E)"; break; }
done
if [[ -n $needs ]]; then
  : "${AMD_TRACKING_ROOT:?run_owner_tests.sh: set AMD_TRACKING_ROOT to an amd-tracking checkout (needed by $needs)}"
  : "${INFERENCEX_E2E:?run_owner_tests.sh: set INFERENCEX_E2E to the inferencex-e2e directory of InferenceX (needed by $needs)}"
fi
if [[ -n ${AMD_TRACKING_ROOT:-} ]]; then
  git -C "$AMD_TRACKING_ROOT" rev-parse --verify -q HEAD >/dev/null 2>&1 || {
    echo "run_owner_tests.sh: AMD_TRACKING_ROOT=$AMD_TRACKING_ROOT is not a git checkout (serving/'s tests read its HEAD; clone it, do not extract it)" >&2
    exit 2; }
  export AMD_TRACKING_ROOT
  export AMD_TRACKING_TREE=${AMD_TRACKING_TREE:-$AMD_TRACKING_ROOT}
fi
[[ -z ${INFERENCEX_E2E:-} ]] || export INFERENCEX_E2E
if [[ -n ${OWNER_TESTS_PORT_RANGE:-} ]]; then
  [[ $OWNER_TESTS_PORT_RANGE =~ ^([0-9]+)-([0-9]+)$ ]] && (( 1 <= BASH_REMATCH[1] && BASH_REMATCH[1] <= BASH_REMATCH[2]
    && BASH_REMATCH[2] <= 65535 )) || {
    echo "run_owner_tests.sh: OWNER_TESTS_PORT_RANGE=$OWNER_TESTS_PORT_RANGE is not LO-HI (1 <= LO <= HI <= 65535)" >&2
    exit 2; }
fi
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
mkdir -p "$OUT/stub-bin"
for name in amd-smi rocm-smi; do
  cat > "$OUT/stub-bin/$name" <<STUB
#!/usr/bin/env bash
printf '%s\n' "$name \$*" >> "$OUT/smi-calls.log"
echo "$name: stub of run_owner_tests.sh, no GPU query from a test" >&2
exit 1
STUB
  chmod +x "$OUT/stub-bin/$name"
done
export PATH="$OUT/stub-bin:$PATH" PYTHONDONTWRITEBYTECODE=1 LC_ALL=C
if [[ -n ${OWNER_TESTS_PORT_RANGE:-} ]]; then
  shim=$HERE/portshim
  export PORT_SHIM_RANGE=$OWNER_TESTS_PORT_RANGE PORT_SHIM_LOG=$OUT/port-binds.log
  PORT_SHIM_HOST_NETNS=$(readlink /proc/self/ns/net 2>/dev/null || true)
  export PORT_SHIM_HOST_NETNS
  export PYTHONPATH="$shim${PYTHONPATH:+:$PYTHONPATH}"
fi
for f in ${files[@]+"${files[@]}"}; do
  log=$OUT/$(printf '%s' "$f" | tr / _).log
  case $(basename "$f") in
    test_*.sh) run=(bash) ;;
    *) run=(python3 -m pytest -q -p no:cacheprovider) ;;
  esac
  rc=0
  (cd "$(dirname "$f")" && timeout 1200 "${run[@]}" "$(basename "$f")" > "$log" 2>&1) || rc=$?
  if [[ ${run[0]} == python3 ]] && (( rc == 5 )); then
    line="no tests collected (pytest exit 5)"
    if grep -Eq "^if __name__ == ['\"]__main__['\"]:" "$f"; then
      echo "== run_owner_tests.sh: pytest collected no test; python3 $(basename "$f")" >> "$log"
      src=0
      (cd "$(dirname "$f")" && timeout 1200 python3 "$(basename "$f")" >> "$log" 2>&1) || src=$?
      line="$line; as a script, exit $src: $(tail -1 "$log")"
    fi
    echo "$f: $line"
    continue
  fi
  echo "$f: $(tail -1 "$log")"
done
