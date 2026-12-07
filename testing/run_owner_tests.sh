#!/usr/bin/env bash
# run_owner_tests.sh TREE OUTDIR [GLOB...]
# Run the serving owner tests of TREE (a clone of this toolkit at one commit), one pytest per file from the
# file's directory, and print one line per file, "PATH: <the last line of its pytest output>", so a base
# tree's counts can be compared with a head tree's. The files, in this order, are the TREE-relative globs
#   serving/test_*.py tokenspeed/serving/test_*.py tokenspeed/test_install.py
#   tokenspeed/serving/sustained/test_*.py tokenspeed/serving/correctness/test_*.py
# or, when given, GLOB... instead (TREE-relative, quoted so that TREE expands them, e.g.
# 'tokenspeed/step-timing/test_*.py': another owner's tests, run the same way). C collation; a pattern that
# matches no file is skipped.
# Required environment, no default: AMD_TRACKING_ROOT (an amd-tracking git checkout, serving/'s ports read it
# and record its `git rev-parse HEAD`, so a `git archive` extract fails their tests: refused, exit 2) and
# INFERENCEX_E2E (InferenceX's inferencex-e2e directory, serving/test_agentx_probe.py reads it).
# Each pytest (-q -p no:cacheprovider, PYTHONDONTWRITEBYTECODE=1, timeout 1200 s) writes its whole output
# to OUTDIR/<PATH with "/" as "_">.log. No test queries the GPUs: OUTDIR/stub-bin, first on PATH, holds
# amd-smi and rocm-smi stubs that append their call to OUTDIR/smi-calls.log, say so on stderr and exit 1.
# Exit 0 once every file ran (a failing file is a line, not the exit status); 2 on a usage error.
set -euo pipefail
[[ $# -ge 2 ]] || { sed -n '2,17p' "$0" >&2; exit 2; }
: "${AMD_TRACKING_ROOT:?run_owner_tests.sh: set AMD_TRACKING_ROOT to an amd-tracking checkout}"
: "${INFERENCEX_E2E:?run_owner_tests.sh: set INFERENCEX_E2E to the inferencex-e2e directory of InferenceX}"
git -C "$AMD_TRACKING_ROOT" rev-parse --verify -q HEAD >/dev/null 2>&1 || {
  echo "run_owner_tests.sh: AMD_TRACKING_ROOT=$AMD_TRACKING_ROOT is not a git checkout (serving/'s tests read its HEAD; clone it, do not extract it)" >&2
  exit 2; }
export AMD_TRACKING_ROOT INFERENCEX_E2E
TREE=$(cd "$1" && pwd)
mkdir -p "$2"
OUT=$(cd "$2" && pwd)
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
cd "$TREE"
patterns=('serving/test_*.py' 'tokenspeed/serving/test_*.py' 'tokenspeed/test_install.py'
          'tokenspeed/serving/sustained/test_*.py' 'tokenspeed/serving/correctness/test_*.py')
if (( $# > 2 )); then
  patterns=("${@:3}")
fi
for pattern in "${patterns[@]}"; do
  for f in $pattern; do
    [[ -f $f ]] || continue
    log=$OUT/$(printf '%s' "$f" | tr / _).log
    (cd "$(dirname "$f")" && timeout 1200 python3 -m pytest -q -p no:cacheprovider "$(basename "$f")" > "$log" 2>&1) || true
    echo "$f: $(tail -1 "$log")"
  done
done
