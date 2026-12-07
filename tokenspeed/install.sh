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

set -euo pipefail

checkout=$(cd "${1:-${DEVENV_WORKSPACE_ROOT:-$HOME}/tokenspeed}" && pwd)
python=python3
export PIP_BREAK_SYSTEM_PACKAGES=1 MAX_JOBS="${MAX_JOBS:-$(nproc)}"
rev=$(git -C "$checkout" rev-parse HEAD)
editable=(--no-build-isolation --config-settings editable_mode=compat --editable)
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
    if name != "tokenspeed_scheduler" and checkout not in source.parents:
        sys.exit(f'{name} resolves to {source}, not into {checkout}')
    if imports:
        module = importlib.import_module(name)
        if name != "tokenspeed_scheduler" and checkout not in Path(module.__file__).resolve().parents:
            sys.exit(f'{name} loads from {module.__file__}, not from {checkout}')
print("packages resolve into the checkout" + (" and import" if imports else " (INSTALL_IMPORT_CHECK=1 also imports them)"))
EOF
)
echo "TokenSpeed $rev from $checkout installed into $(command -v "$python")"
