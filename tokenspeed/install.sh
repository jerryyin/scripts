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
# installs a minimal toolchain into CARGO_HOME and RUSTUP_HOME (`sh.rustup.rs -y --profile minimal
# --default-toolchain <INSTALL_RUST_TOOLCHAIN, default stable> --no-modify-path`, so no shell profile is edited and nothing lands under
# $HOME) before any package is installed. That install needs RUSTUP_HOME set as well (else exit 1, since
# rustup would put its toolchains in ~/.rustup), plus curl and network access. Without CARGO_HOME, cargo
# is whatever PATH holds, and the engine step installs Rust itself when cargo is missing.
#
# Rust toolchain: INSTALL_RUST_TOOLCHAIN (default stable) is rustup's --default-toolchain above and is exported as
# RUSTUP_TOOLCHAIN for the whole install, so a rustup-managed cargo builds the engine with it (the engine's
# rust-toolchain.toml says only "stable", which moved from rustc 1.100.1 to 1.101.0 between two installs of
# dsv41-mi355-dep8-rebuild-on-main round 2); give a version (e.g. 1.101.0) to pin it. The stamp records it and
# `rustc --version` (rust_toolchain, rustc).
#
# Kernel extras: INSTALL_KERNEL_EXTRAS=NAME[,NAME...] installs tokenspeed-kernel with those optional extras (its setup.py
# extras_require, one requirements/rocm-NAME.txt each: `ep8-decode` holds the reference's EP8 decode kernels), adds each
# file's lines to the dry run's union, and records them in the stamp (kernel_extras); unset, the kernel installs without
# extras, as before. A name without its requirements file stops the script (exit 2) before anything is installed.
#
# Check only: INSTALL_CHECK_ONLY=1 installs and stamps nothing and runs only the check on what the first python3
# on PATH already has (e.g. a per-build venv made earlier), printing the stamp first (so a failing check still
# shows what the environment was built from) and then where each package resolves.
#
# Dry run: INSTALL_DRY_RUN=1 installs nothing, writes no stamp and needs no Rust. It writes the union of the
# requirements the install steps resolve (requirements.txt: tokenspeed-kernel's rocm.txt and rocm-thirdparty.txt
# without the local tokenspeed-kernel-amd, then tokenspeed-kernel-amd's dependencies, tokenspeed-engine's build
# requires and dependencies, tokenspeed-scheduler's and python/'s without the local packages; a missing file is
# skipped) into INSTALL_DRY_RUN_DIR (default a new directory under TMPDIR), runs
# `python3 -m pip install --dry-run --report report.json -r requirements.txt` there (pip resolves from its index:
# network), prints each package it would install beside the version installed now, and exits 3 when torch,
# torchvision or torchaudio would change (0 otherwise; r2c-reinstall resolved this union by hand before installing).
#
# Compile only: INSTALL_COMPILE_ONLY=DIR installs and stamps nothing and writes nothing into the interpreter: it compiles the
# two compiled packages from the checkout as the install does, as wheels into DIR -- tokenspeed-scheduler with
# `pip wheel --no-deps` (build isolation, as the install's `pip install ./tokenspeed-scheduler`), then tokenspeed-engine
# with `pip wheel --no-deps --no-build-isolation` (the build test/ci_system/engine_cache.py runs on a wheel-cache miss) --
# printing "compile PACKAGE: exit N" for each and exiting 1 when one failed. The engine's build requirements and
# dependencies must be installed already (the install would `pip install` them): it checks them first and exits 4 naming
# those missing, before compiling anything. Rust as for the install (CARGO_HOME, RUSTUP_HOME, INSTALL_RUST_TOOLCHAIN); with
# no cargo it exits 1 instead of letting the engine step install rustup under $HOME. Point CARGO_TARGET_DIR and TMPDIR at a
# write root: the engine's cargo build writes to CARGO_TARGET_DIR (default the checkout's tokenspeed-engine/target) and the
# scheduler's CMake build to the checkout's tokenspeed-scheduler/build. It lets a worker check that a change to the
# compiled directories builds before a reinstall, while a measurement holds the installed build (r2-s1).

set -euo pipefail

checkout=$(cd "${1:-${DEVENV_WORKSPACE_ROOT:-$HOME}/tokenspeed}" && pwd)
python=python3
export PIP_BREAK_SYSTEM_PACKAGES=1 MAX_JOBS="${MAX_JOBS:-$(nproc)}"
rev=$(git -C "$checkout" rev-parse HEAD)
editable=(--no-build-isolation --config-settings editable_mode=compat --editable)
extras=${INSTALL_KERNEL_EXTRAS:-}
[[ $extras =~ ^([a-z0-9][a-z0-9-]*(,[a-z0-9][a-z0-9-]*)*)?$ ]] || {
    echo "error: INSTALL_KERNEL_EXTRAS=$extras is not a comma list of extra names" >&2; exit 2; }
for extra in ${extras//,/ }; do
    [ -f "$checkout/tokenspeed-kernel/python/requirements/rocm-$extra.txt" ] || {
        echo "error: tokenspeed-kernel has no extra $extra (no requirements/rocm-$extra.txt)" >&2; exit 2; }
done
kernel=./tokenspeed-kernel/python${extras:+[$extras]}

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
        sh -s -- -y --profile minimal --default-toolchain "${INSTALL_RUST_TOOLCHAIN:-stable}" --no-modify-path || return 1
    [ -x "$CARGO_HOME/bin/cargo" ] || { echo "error: rustup left no $CARGO_HOME/bin/cargo" >&2; return 1; }
    "$CARGO_HOME/bin/cargo" --version >&2
}
if [ "${INSTALL_DRY_RUN:-0}" = 1 ]; then  # the dry resolve of the header: nothing installed, no stamp, no Rust
    dry=${INSTALL_DRY_RUN_DIR:-$(mktemp -d "${TMPDIR:-/tmp}/install-dry-run.XXXXXX")}
    mkdir -p "$dry"
    "$python" - "$checkout" "$extras" > "$dry/requirements.txt" <<'UNION'
import pathlib, sys, tomllib
M = pathlib.Path(sys.argv[1])
def toml(path):
    return tomllib.loads((M / path).read_text()) if (M / path).is_file() else {}
out = []
extras = [f"rocm-{name}.txt" for name in sys.argv[2].split(",") if name]
for f in ("rocm.txt", "rocm-thirdparty.txt", *extras):
    path = M / "tokenspeed-kernel/python/requirements" / f
    for line in (path.read_text().splitlines() if path.is_file() else []):
        line = line.strip()
        if line and not line.startswith("#") and not line.startswith("tokenspeed-kernel-amd"):
            out.append(line)
amd = toml("tokenspeed-kernel-amd/pyproject.toml").get("project", {}).get("dependencies", [])
eng = toml("tokenspeed-engine/pyproject.toml")
sch = toml("tokenspeed-scheduler/pyproject.toml").get("project", {}).get("dependencies", [])
py = [d for d in toml("python/pyproject.toml").get("project", {}).get("dependencies", [])
      if not d.startswith(("tokenspeed-kernel", "tokenspeed-engine"))]
print("\n".join(dict.fromkeys(out + amd + eng.get("build-system", {}).get("requires", [])
                             + eng.get("project", {}).get("dependencies", []) + sch + py)))
UNION
    echo "requirements: $dry/requirements.txt ($(wc -l < "$dry/requirements.txt") lines)"
    "$python" -m pip install --quiet --dry-run --report "$dry/report.json" -r "$dry/requirements.txt"
    rc=0
    "$python" - "$dry/report.json" <<'GUARD' || rc=$?
import importlib.metadata, json, re, sys
report = json.load(open(sys.argv[1]))
norm = lambda name: re.sub(r"[-_.]+", "-", name).lower()
installed = {norm(d.metadata["Name"]): d.version for d in importlib.metadata.distributions() if d.metadata["Name"]}
changed = []
for item in report.get("install", []):
    name, version = item["metadata"]["name"], item["metadata"]["version"]
    print(f"would install {name}=={version} (installed: {installed.get(norm(name), 'none')})")
    if norm(name) in ("torch", "torchvision", "torchaudio"):
        changed.append(f"{name} {installed.get(norm(name), 'none')} -> {version}")
print(f"{len(report.get('install', []))} to install (report {sys.argv[1]})")
if changed:
    print("error: the install would change " + ", ".join(changed), file=sys.stderr)
    sys.exit(3)
print("torch, torchvision and torchaudio unchanged")
GUARD
    exit "$rc"
fi
if [ -n "${INSTALL_COMPILE_ONLY:-}" ]; then  # the compile of the header: wheels into DIR, nothing installed, no stamp
    out=$(mkdir -p "$INSTALL_COMPILE_ONLY" && cd "$INSTALL_COMPILE_ONLY" && pwd)
    export RUSTUP_TOOLCHAIN="${INSTALL_RUST_TOOLCHAIN:-stable}"
    engine=0
    [ -f "$checkout/test/ci_system/install_tokenspeed_engine.sh" ] && [ -d "$checkout/tokenspeed-engine" ] && engine=1
    if (( engine )); then
        missing=$("$python" - "$checkout/tokenspeed-engine/pyproject.toml" <<'REQUIRES'
import importlib.metadata, re, sys, tomllib
project = tomllib.loads(open(sys.argv[1]).read())
try:
    from packaging.requirements import Requirement
except ImportError:  # names only
    Requirement = None
for text in project.get("build-system", {}).get("requires", []) + project.get("project", {}).get("dependencies", []):
    name = Requirement(text).name if Requirement else re.split(r"[<>=!~\[;\s]", text, maxsplit=1)[0]
    try:
        version = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        print(text)
        continue
    if Requirement and not Requirement(text).specifier.contains(version, prereleases=True):
        print(f"{text} (installed {version})")
REQUIRES
        ) || exit 1
        if [ -n "$missing" ]; then
            echo "error: the engine's build requirements are not installed (the install would pip install them):" >&2
            printf '%s\n' "$missing" | sed 's/^/  /' >&2
            exit 4
        fi
        cargo_home_rust "$checkout" || exit 1
        if ! command -v cargo > /dev/null || ! cargo --version > /dev/null 2>&1; then
            echo "error: no working cargo on PATH; set CARGO_HOME and RUSTUP_HOME (rustup installs there)" >&2
            exit 1
        fi
    fi
    cd "$checkout"
    status=0
    if [ -d tokenspeed-scheduler ]; then
        rc=0
        "$python" -m pip wheel --no-deps --wheel-dir "$out" ./tokenspeed-scheduler || rc=$?
        echo "compile tokenspeed-scheduler: exit $rc"
        (( rc )) && status=1
    fi
    if (( engine )); then
        rc=0
        "$python" -m pip wheel --no-deps --no-build-isolation --wheel-dir "$out" ./tokenspeed-engine || rc=$?
        echo "compile tokenspeed-engine: exit $rc"
        (( rc )) && status=1
    fi
    echo "compiled $rev from $checkout into $out: $(cd "$out" && ls -1 ./*.whl 2>/dev/null | wc -l) wheel(s)"
    exit "$status"
fi
if [ "${INSTALL_CHECK_ONLY:-0}" != 1 ]; then  # the install and its stamp (not indented: the original's lines)
export RUSTUP_TOOLCHAIN="${INSTALL_RUST_TOOLCHAIN:-stable}"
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
    "$python" -m pip install "${editable[@]}" "$kernel"
"$python" -m pip install ./tokenspeed-scheduler
"$python" -m pip install --force-reinstall --no-deps ./tokenspeed-scheduler
# Older checkouts predate tokenspeed-engine.
if [ -f test/ci_system/install_tokenspeed_engine.sh ]; then
    WORKSPACE="$checkout" PYTHON="$python" bash test/ci_system/install_tokenspeed_engine.sh
fi
"$python" -m pip install "${editable[@]}" ./python
set +x
# The engine step may have installed Rust into ~/.cargo for its own process only.
rustc_version=$({ command -v rustc > /dev/null && rustc --version; } 2>/dev/null ||
    { [ -x "$HOME/.cargo/bin/rustc" ] && "$HOME/.cargo/bin/rustc" --version; } 2>/dev/null || true)

# The compiled packages' metadata names no commit, so stamp what they were built from beside them:
# tokenspeed-build.json in the interpreter's purelib (HEAD and the compiled directories' git status),
# which manage_server.py run records in run.json as tokenspeed_build.
"$python" - "$checkout" "$rev" "$RUSTUP_TOOLCHAIN" "$rustc_version" "$extras" <<'STAMP'
import datetime, json, subprocess, sys, sysconfig
from pathlib import Path
checkout, rev, *rust = sys.argv[1:]
toolchain, rustc, extras = (rust + ["", "", ""])[:3]
compiled = [d for d in ("tokenspeed-scheduler", "tokenspeed-engine") if (Path(checkout) / d).is_dir()]
status = subprocess.run(["git", "-C", checkout, "status", "--porcelain", "--", *compiled], check=True,
                        capture_output=True, text=True).stdout.splitlines()
stamp = Path(sysconfig.get_paths()["purelib"]) / "tokenspeed-build.json"
stamp.write_text(json.dumps({"schema_version": 1, "checkout": checkout, "head": rev, "compiled": compiled,
                             "compiled_changes": status, "python": sys.executable,
                             "rust_toolchain": toolchain or None, "rustc": rustc or None,
                             "kernel_extras": [name for name in extras.split(",") if name],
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
