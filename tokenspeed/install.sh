#!/bin/bash
# Install every TokenSpeed package from a checkout into the system python3.
#
# usage: install.sh [checkout]    (default: ${DEVENV_WORKSPACE_ROOT:-$HOME}/tokenspeed)
#
# Follows the order of the checkout's docker/Dockerfile.amd, with two differences:
# the Python-only packages (tokenspeed-kernel-amd, tokenspeed-kernel, python) are
# editable so source edits apply at the next start, and in compat mode, which puts
# each source root on sys.path through a plain .pth line that Pyright and other
# static tools can follow. The compiled packages (scheduler, engine) are rebuilt
# on every run because their versions do not change with their source.
# Prerequisites (torch, ROCm requirements, apt packages) come from
# setup/linux/packages/tokenspeed.sh, which leaves these packages to this script.
#
# GPU: the install itself needs none. It checks where the packages resolve from without importing
# them (importlib.util.find_spec runs no package code). Importing TokenSpeed initialises the GPU
# runtime, so the import check is opt-in: INSTALL_IMPORT_CHECK=1 imports every package as well, and
# must run under the caller's GPU lease (e.g. the campaign's locked-job.sh with GPU_LEASE_COUNT=1
# around this script), never on a host's GPUs without one.
#
# Rust (the engine step builds tokenspeed-engine with cargo): with CARGO_HOME set, $CARGO_HOME/bin goes
# first on PATH, and when the checkout has the engine step and $CARGO_HOME/bin/cargo is missing, rustup
# installs a minimal stable toolchain into CARGO_HOME and RUSTUP_HOME (`sh.rustup.rs -y --profile minimal
# --default-toolchain stable --no-modify-path`, so no shell profile is edited and nothing lands under
# $HOME) before any package is installed. That install needs RUSTUP_HOME set as well (else exit 1, since
# rustup would put its toolchains in ~/.rustup), plus curl and network access. Without CARGO_HOME, cargo
# is whatever PATH holds, and the engine step installs Rust itself when cargo is missing.
#
# Check only: INSTALL_CHECK_ONLY=1 installs and stamps nothing and runs only the check on what the first python3
# on PATH already has (e.g. a per-build venv made earlier), printing the stamp first (so a failing check still
# shows what the environment was built from) and then where each package resolves.

set -euo pipefail

checkout=$(cd "${1:-${DEVENV_WORKSPACE_ROOT:-$HOME}/tokenspeed}" && pwd)
python=python3
export PIP_BREAK_SYSTEM_PACKAGES=1 MAX_JOBS="${MAX_JOBS:-$(nproc)}"
rev=$(git -C "$checkout" rev-parse HEAD)
editable=(--no-build-isolation --config-settings editable_mode=compat --editable)

# cargo_home_rust CHECKOUT: the CARGO_HOME toolchain of the header (returns 1 when it cannot provide one).
cargo_home_rust() {
    [ -n "${CARGO_HOME:-}" ] || return 0
    export CARGO_HOME PATH="$CARGO_HOME/bin:$PATH"
    if [ -x "$CARGO_HOME/bin/cargo" ] || [ ! -f "$1/test/ci_system/install_tokenspeed_engine.sh" ]; then
        return 0
    fi
    if [ -z "${RUSTUP_HOME:-}" ]; then
        echo "error: CARGO_HOME=$CARGO_HOME has no bin/cargo; set RUSTUP_HOME too to install rustup there, not under \$HOME" >&2
        return 1
    fi
    export RUSTUP_HOME
    mkdir -p "$CARGO_HOME" "$RUSTUP_HOME" || return 1
    echo "installing rustup into CARGO_HOME=$CARGO_HOME RUSTUP_HOME=$RUSTUP_HOME" >&2
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs |
        sh -s -- -y --profile minimal --default-toolchain stable --no-modify-path || return 1
    [ -x "$CARGO_HOME/bin/cargo" ] || { echo "error: rustup left no $CARGO_HOME/bin/cargo" >&2; return 1; }
    "$CARGO_HOME/bin/cargo" --version >&2
}
if [ "${INSTALL_CHECK_ONLY:-0}" != 1 ]; then  # the install and its stamp (not indented: the original's lines)
cargo_home_rust "$checkout" || exit 1
# The engine step installs Rust when cargo is missing, but not when it is present and broken.
if [ -f "$checkout/test/ci_system/install_tokenspeed_engine.sh" ] && command -v cargo > /dev/null &&
        ! cargo --version > /dev/null 2>&1; then
    echo "error: $(command -v cargo) does not run; check RUSTUP_HOME and CARGO_HOME" >&2
    exit 1
fi

cd "$checkout"
set -x
# tokenspeed-kernel-amd must be present before tokenspeed-kernel resolves its ROCm requirements.
"$python" -m pip install --force-reinstall --no-deps "${editable[@]}" ./tokenspeed-kernel-amd
TOKENSPEED_KERNEL_BACKEND=rocm TOKENSPEED_KERNEL_GIT_SHA="$rev" \
    "$python" -m pip install "${editable[@]}" ./tokenspeed-kernel/python
"$python" -m pip install ./tokenspeed-scheduler
"$python" -m pip install --force-reinstall --no-deps ./tokenspeed-scheduler
# Older checkouts predate tokenspeed-engine.
if [ -f test/ci_system/install_tokenspeed_engine.sh ]; then
    WORKSPACE="$checkout" PYTHON="$python" bash test/ci_system/install_tokenspeed_engine.sh
fi
"$python" -m pip install "${editable[@]}" ./python
set +x

# The compiled packages' metadata names no commit, so stamp what they were built from beside them:
# tokenspeed-build.json in the interpreter's purelib (HEAD and the compiled directories' git status),
# which manage_server.py run records in run.json as tokenspeed_build.
"$python" - "$checkout" "$rev" <<'STAMP'
import datetime, json, subprocess, sys, sysconfig
from pathlib import Path
checkout, rev = sys.argv[1:]
compiled = [d for d in ("tokenspeed-scheduler", "tokenspeed-engine") if (Path(checkout) / d).is_dir()]
status = subprocess.run(["git", "-C", checkout, "status", "--porcelain", "--", *compiled], check=True,
                        capture_output=True, text=True).stdout.splitlines()
stamp = Path(sysconfig.get_paths()["purelib"]) / "tokenspeed-build.json"
stamp.write_text(json.dumps({"schema_version": 1, "checkout": checkout, "head": rev, "compiled": compiled,
                             "compiled_changes": status, "python": sys.executable,
                             "installed_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")},
                            indent=1) + "\n")
print(f"stamped {stamp}: {rev}, {len(status)} changed path(s) in {', '.join(compiled) or 'no compiled package'}")
STAMP
else  # the stamp first, so that a failing check below still shows what the environment was built from
    stamp=$("$python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')/tokenspeed-build.json
    echo "stamp $stamp:"
    cat "$stamp" 2>/dev/null || echo "(no stamp)"
fi

# Run from / so the checkout's directories cannot satisfy the lookups. Without INSTALL_IMPORT_CHECK=1
# nothing is imported (no GPU); with it, every package is imported too (under the caller's GPU lease).
(cd / && "$python" - "$checkout" "${INSTALL_IMPORT_CHECK:-0}" <<'EOF'
import importlib, importlib.util, sys
from pathlib import Path
checkout, imports = Path(sys.argv[1]), sys.argv[2] == "1"
for name in ("tokenspeed", "tokenspeed_kernel", "tokenspeed_kernel_amd", "tokenspeed_scheduler"):
    spec = importlib.util.find_spec(name)
    if spec is None or spec.origin is None:
        sys.exit(f'{name} is not installed')
    source = Path(spec.origin).resolve()
    print(f"{name}: {source}")
    if name != "tokenspeed_scheduler" and checkout not in source.parents:
        sys.exit(f'{name} resolves to {source}, not into {checkout}')
    if imports:
        module = importlib.import_module(name)
        if name != "tokenspeed_scheduler" and checkout not in Path(module.__file__).resolve().parents:
            sys.exit(f'{name} loads from {module.__file__}, not from {checkout}')
engine = importlib.util.find_spec("tokenspeed_engine")  # older checkouts have none
print(f"tokenspeed_engine: {Path(engine.origin).resolve() if engine and engine.origin else 'absent'}")
print(f"interpreter: {sys.executable} (prefix {sys.prefix})")
print("packages resolve into the checkout" + (" and import" if imports else " (INSTALL_IMPORT_CHECK=1 also imports them)"))
EOF
)
if [ "${INSTALL_CHECK_ONLY:-0}" = 1 ]; then
    echo "checked $(command -v "$python") against $checkout ($rev)"
else
    echo "TokenSpeed $rev from $checkout installed into $(command -v "$python")"
fi
