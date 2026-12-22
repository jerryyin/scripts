#!/usr/bin/env python3
"""Create a provenance-bound venv, Docker or unpacked-image runtime for an engine commit.

``--kind image`` serves hosts without Docker: it fetches an OCI/Docker image anonymously over the
registry HTTP API (``--from-image REGISTRY/REPO:TAG@sha256:DIGEST``), verifies the manifest and every
layer digest, unpacks the layers in order with whiteouts under ``--unpack-to`` (symlinks resolved
inside the root, never on the host), and writes ``runtime.env``: a sourceable file that runs the
image's Python from the host with the host's glibc and the image's other libraries, its ``Env``
rewritten into the root, and the image's absolute paths (``/opt/rocm``, ``/sgl-workspace``, ...)
redirected by ``PATH``/``LD_LIBRARY_PATH``/``PYTHONPATH``. ``runtime.env`` leaves ``HOME`` to the caller (the image's
``Env`` HOME is dropped, and the image's ``/root`` is ``RT_HOME``), so users of one shared, read-only runtime write
their homes where they point them, never into the runtime. A complete image runtime gets ``READY`` (write_ready:
image, digests, layer count) after ``runtime.json``; other jobs wait for it, and a rerun adds it to a runtime built
without it.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=("venv", "docker", "image"), required=True)
    parser.add_argument("--engine", required=True)
    parser.add_argument("--commit", help="engine commit (venv/docker: the worktree's HEAD)")
    parser.add_argument("--worktree", type=Path)
    parser.add_argument("--runtime-root", type=Path)
    parser.add_argument("--build-plan", type=Path)
    parser.add_argument("--python", type=Path)
    parser.add_argument("--dockerfile", type=Path)
    parser.add_argument(
        "--from-image",
        help="image mode: REGISTRY/REPO:TAG@sha256:DIGEST (docker.io when no registry is named)",
    )
    parser.add_argument("--unpack-to", type=Path, help="image mode: the runtime directory to create")
    parser.add_argument(
        "--platform", default="linux/amd64", help="image mode: platform picked from an image index"
    )
    parser.add_argument(
        "--keep-blobs", action="store_true", help="image mode: keep compressed layers after unpacking"
    )
    parser.add_argument("--execute", action="store_true")
    parser.add_argument(
        "--resolve-only",
        action="store_true",
        help="image mode: resolve the manifest for --platform and read the image config, download no layer and "
        "unpack nothing (no --unpack-to); prints digests, layer count, compressed size, created, labels and Env",
    )
    args = parser.parse_args()
    if args.kind == "image":
        if not args.from_image or (args.unpack_to is None and not args.resolve_only):
            parser.error("--kind image needs --from-image and --unpack-to (or --resolve-only)")
    else:
        missing = [
            name
            for name in ("commit", "worktree", "runtime_root", "build_plan")
            if getattr(args, name) is None
        ]
        if missing:
            parser.error(f"--kind {args.kind} needs " + ", ".join("--" + m.replace("_", "-") for m in missing))
    return args


# ---------------------------------------------------------------- image mode

MANIFEST_ACCEPT = ", ".join(
    (
        "application/vnd.oci.image.index.v1+json",
        "application/vnd.docker.distribution.manifest.list.v2+json",
        "application/vnd.oci.image.manifest.v1+json",
        "application/vnd.docker.distribution.manifest.v2+json",
    )
)
INDEX_TYPES = {
    "application/vnd.oci.image.index.v1+json",
    "application/vnd.docker.distribution.manifest.list.v2+json",
}
# glibc's own objects: the image's copies are hidden so every process (the image's Python and the
# host tools it starts) runs on the host's loader and libc, which are at least as new.
GLIBC_OBJECTS = re.compile(
    r"^(ld-linux.*|libc|libm|libmvec|libpthread|libdl|librt|libutil|libresolv|libanl|libnsl|"
    r"libBrokenLocale|libnss_[a-z]+|libthread_db|libcrypt|libc_malloc_debug|libmemusage|libpcprofile)"
    r"([.-].*)?\.so(\..*)?$"
)


def parse_image_ref(ref: str) -> dict[str, str | None]:
    """Split REGISTRY/REPO[:TAG][@sha256:DIGEST] the way the Docker CLI does."""
    digest = None
    if "@" in ref:
        ref, digest = ref.split("@", 1)
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
            raise ValueError(f"bad image digest: {digest!r}")
    first, _, rest = ref.partition("/")
    if rest and ("." in first or ":" in first or first == "localhost"):
        registry, path = first, rest
    else:
        registry, path = "docker.io", ref
    tag = None
    last = path.rsplit("/", 1)[-1]
    if ":" in last:
        path, tag = path.rsplit(":", 1)
    if registry == "docker.io":
        registry = "registry-1.docker.io"
        if "/" not in path:
            path = "library/" + path
    if tag is None and digest is None:
        tag = "latest"
    return {"registry": registry, "repository": path, "tag": tag, "digest": digest}


class Registry:
    """Anonymous registry v2 client: bearer token from the registry's own auth challenge."""

    def __init__(self, registry: str, repository: str) -> None:
        self.base = f"https://{registry}/v2/{repository}"
        self.repository = repository
        self.token: str | None = None

    def _authorize(self, challenge: str) -> None:
        fields = dict(re.findall(r'(\w+)="([^"]*)"', challenge))
        query = {"service": fields.get("service", ""), "scope": f"repository:{self.repository}:pull"}
        url = fields["realm"] + "?" + urllib.parse.urlencode(query)
        with urllib.request.urlopen(url, timeout=60) as response:
            payload = json.load(response)
        self.token = payload.get("token") or payload.get("access_token")

    def open(self, path: str, accept: str | None = None):
        for _attempt in range(2):
            request = urllib.request.Request(self.base + path)
            if accept:
                request.add_header("Accept", accept)
            if self.token:
                request.add_header("Authorization", f"Bearer {self.token}")
            try:
                return urllib.request.urlopen(request, timeout=300)
            except urllib.error.HTTPError as error:
                challenge = error.headers.get("WWW-Authenticate", "")
                if error.code == 401 and challenge.lower().startswith("bearer"):
                    self._authorize(challenge)
                    continue
                raise
        raise RuntimeError(f"registry refused {self.base + path} after authorizing")

    def manifest(self, reference: str) -> tuple[bytes, str]:
        with self.open(f"/manifests/{reference}", MANIFEST_ACCEPT) as response:
            body = response.read()
        return body, "sha256:" + hashlib.sha256(body).hexdigest()

    def blob(self, digest: str, destination: Path) -> None:
        if destination.is_file() and file_digest(destination) == digest:
            return
        partial = destination.with_suffix(".partial")
        hasher = hashlib.sha256()
        with self.open(f"/blobs/{digest}") as response, partial.open("wb") as out:
            while chunk := response.read(1 << 22):
                hasher.update(chunk)
                out.write(chunk)
        actual = "sha256:" + hasher.hexdigest()
        if actual != digest:
            partial.unlink()
            raise RuntimeError(f"blob {digest} downloaded with digest {actual}")
        partial.rename(destination)


def file_digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 22):
            hasher.update(chunk)
    return "sha256:" + hasher.hexdigest()


def resolve_manifest(client: Registry, ref: dict[str, str | None], platform: str) -> dict[str, object]:
    reference = ref["digest"] or ref["tag"]
    body, digest = client.manifest(str(reference))
    if ref["digest"] and digest != ref["digest"]:
        raise RuntimeError(f"manifest digest {digest} != requested {ref['digest']}")
    manifest = json.loads(body)
    result: dict[str, object] = {"requested_digest": digest}
    media = manifest.get("mediaType", "")
    if media in INDEX_TYPES or "manifests" in manifest:
        os_name, _, arch = platform.partition("/")
        chosen = [
            entry
            for entry in manifest["manifests"]
            if entry.get("platform", {}).get("os") == os_name
            and entry.get("platform", {}).get("architecture") == arch
        ]
        if not chosen:
            raise RuntimeError(f"image index has no {platform} manifest")
        result["index_digest"] = digest
        body, digest = client.manifest(chosen[0]["digest"])
        if digest != chosen[0]["digest"]:
            raise RuntimeError(f"platform manifest digest {digest} != {chosen[0]['digest']}")
        manifest = json.loads(body)
    result.update({"manifest_digest": digest, "manifest": manifest})
    return result


def resolve_in_root(root: Path, relative: str, *, follow_last: bool) -> Path:
    """Resolve RELATIVE under ROOT as if ROOT were '/', following symlinks inside ROOT only."""
    parts = [part for part in relative.split("/") if part not in ("", ".")]
    current: list[str] = []
    hops = 0
    while parts:
        part = parts.pop(0)
        if part == "..":
            if current:
                current.pop()
            continue
        candidate = root.joinpath(*current, part)
        if (parts or follow_last) and candidate.is_symlink():
            hops += 1
            if hops > 64:
                raise RuntimeError(f"symlink loop resolving {relative!r} in {root}")
            target = os.readlink(candidate)
            if target == str(root) or target.startswith(str(root) + "/"):
                target = target[len(str(root)):] or "/"  # a link relocate_python already moved into ROOT
            if target.startswith("/"):
                current = []
            parts = [p for p in target.split("/") if p not in ("", ".")] + parts
            continue
        current.append(part)
    return root.joinpath(*current)


def remove_path(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.is_dir():
        shutil.rmtree(path)
    elif os.path.lexists(path):
        path.unlink()


ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"


def open_layer(layer: Path) -> tarfile.TarFile:
    """A streaming reader of one layer: tar, tar+gzip, or tar+zstd (OCI ...tar+zstd layers)."""
    with layer.open("rb") as handle:
        magic = handle.read(4)
    if magic != ZSTD_MAGIC:
        return tarfile.open(layer, mode="r|*")
    try:
        import zstandard
    except ImportError as error:
        raise RuntimeError(f"{layer} is zstd-compressed; install the zstandard module") from error
    stream = zstandard.ZstdDecompressor().stream_reader(layer.open("rb"), read_size=1 << 22)
    return tarfile.open(fileobj=stream, mode="r|")


def apply_layer(layer: Path, root: Path) -> dict[str, int]:
    """Extract one layer tarball onto ROOT with OCI whiteouts; skip device nodes."""
    counts = {"members": 0, "whiteouts": 0, "opaque": 0, "skipped_devices": 0}
    opened_in_layer: set[str] = set()
    with open_layer(layer) as archive:
        for member in archive:
            counts["members"] += 1
            name = member.name.lstrip("./") if member.name not in (".", "./") else ""
            directory, _, base = name.rpartition("/")
            if base == ".wh..wh..opq":
                target = resolve_in_root(root, directory, follow_last=True)
                if target.is_dir() and directory not in opened_in_layer:
                    for child in target.iterdir():
                        remove_path(child)
                counts["opaque"] += 1
                continue
            if base.startswith(".wh."):
                parent = resolve_in_root(root, directory, follow_last=True)
                remove_path(parent / base[len(".wh."):])
                counts["whiteouts"] += 1
                continue
            if member.ischr() or member.isblk() or member.isfifo():
                counts["skipped_devices"] += 1
                continue
            if not name:
                continue
            parent = resolve_in_root(root, directory, follow_last=True)
            destination = parent / base
            if not str(destination).startswith(str(root)):
                raise RuntimeError(f"layer member {member.name!r} escapes {root}")
            if member.isdir():
                if destination.is_symlink() or (os.path.lexists(destination) and not destination.is_dir()):
                    remove_path(destination)
                destination.mkdir(parents=True, exist_ok=True)
                os.chmod(destination, member.mode & 0o7777 | stat.S_IRWXU)
                opened_in_layer.add(name)
                continue
            parent.mkdir(parents=True, exist_ok=True)
            if os.path.lexists(destination):
                remove_path(destination)
            if member.issym():
                os.symlink(member.linkname, destination)
            elif member.islnk():
                source = resolve_in_root(root, member.linkname, follow_last=False)
                os.link(source, destination)
            else:
                source_handle = archive.extractfile(member)
                assert source_handle is not None
                with destination.open("wb") as out:
                    shutil.copyfileobj(source_handle, out, 1 << 22)
                os.chmod(destination, member.mode & 0o7777 | stat.S_IRUSR | stat.S_IWUSR)
                os.utime(destination, (member.mtime, member.mtime))
    return counts


def image_config_env(config: dict[str, object]) -> dict[str, str]:
    """The image config's Env as a dict (a later KEY= wins)."""
    env: dict[str, str] = {}
    for item in (config.get("config") or {}).get("Env") or []:
        key, _, value = item.partition("=")
        env[key] = value
    return env


def image_env(
    rootfs: Path, config: dict[str, object], runtime_dir: Path, python: str, include_shim: Path | None = None
) -> list[str]:
    """Lines of runtime.env: the image's Env rewritten into ROOTFS plus the host-run plumbing; with INCLUDE_SHIM
    (build_include_shim's directory) first on CPATH."""
    env = image_config_env(config)
    path_keys = {"PATH", "LD_LIBRARY_PATH", "PYTHONPATH", "LIBRARY_PATH", "CPATH", "MANPATH", "PKG_CONFIG_PATH"}
    root = str(rootfs)

    def rewrite(key: str, value: str) -> str:
        if key in path_keys:
            return ":".join(root + item if item.startswith("/") else item for item in value.split(":") if item)
        if value.startswith("/") and (os.path.lexists(rootfs / value.lstrip("/")) or key.endswith(("_PATH", "_HOME", "_DIR", "_ROOT"))):
            return root + value
        return value

    lines = [
        "# generated by prepare_runtime.py --kind image; source it, then run $RT_PYTHON",
        f"export RT_ROOTFS={shell_quote(root)}",
    ]
    for key, value in env.items():
        if key in ("HOME", "HOSTNAME", "TERM"):
            continue
        lines.append(f"export {key}={shell_quote(rewrite(key, value))}")
    # libshadow stands for the image's system library dirs, so it comes after the image's own
    # LD_LIBRARY_PATH as those dirs do in a container (/opt/rocm/lib before a distro libhsa-runtime64)
    lines.append(
        'export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}"'
        + shell_quote(str(runtime_dir / "libshadow"))
    )
    # Tools that default to /opt/rocm (MLIR's ROCDL target finds ld.lld there, hipcc, aiter's JIT) read
    # ROCM_PATH: name the image's own /opt/rocm when its Env does not
    rocm = resolve_in_root(rootfs, "opt/rocm", follow_last=True)
    if rocm.is_dir():
        for key in ("ROCM_PATH", "ROCM_HOME", "HIP_PATH"):
            if key not in env:
                lines.append(f"export {key}={shell_quote(str(rocm))}")
    # HOME stays the caller's: a runtime may be shared and read only (one copy per engine), and an engine writes
    # under ~ (~/.cache, ~/.cargo, ~/.triton). RT_HOME names the image's /root, what the image built there (e.g.
    # SGLang's Rust extensions in ~/.cache/sglang): the toolkit recipes' RECIPE_STATE_DIR seeds its HOME from it
    # (reference-recipe-common.sh recipe_state_seed); a caller who wants a container's HOME in a private runtime
    # sets HOME="$RT_HOME" after sourcing this file.
    home = resolve_in_root(rootfs, "root", follow_last=True)
    home.mkdir(parents=True, exist_ok=True)
    lines.append(f"export RT_HOME={shell_quote(str(home))}")
    lines.append(f"export RT_PYTHON={shell_quote(python)}")
    if include_shim is not None:
        # the image's gcc searches the host's /usr/include: its multiarch Python headers come from the shim
        lines.append(f'export CPATH={shell_quote(str(include_shim))}"${{CPATH:+:$CPATH}}"')
    # the host's tools stay reachable after the image's own (compilers, git, ...)
    lines.append('export PATH="$PATH:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"')
    return lines


def shell_quote(value: str) -> str:
    return "'" + value.replace("'", "'\\''") + "'"


def build_include_shim(rootfs: Path, runtime_dir: Path) -> list[str]:
    """RUNTIME_DIR/include-shim/<multiarch>/python3.X -> ROOTFS/usr/include/<multiarch>/python3.X for each multiarch
    Python header directory of the image (its usr/include/python3.X/pyconfig.h includes
    <multiarch/python3.X/pyconfig.h>, which the image's gcc, run from the host, looks for in the host's /usr/include):
    with the shim on CPATH the image's gcc builds a Python extension (Triton's launcher) for the image's Python. The
    linked directories, relative to usr/include; none (and no shim) when the image has none."""
    include = rootfs / "usr" / "include"
    found = sorted(
        str(header.parent.relative_to(include))
        for header in include.glob("*/python3*/pyconfig.h")
        if header.is_file()
    )
    shim = runtime_dir / "include-shim"
    for relative in found:
        link = shim / relative
        link.parent.mkdir(parents=True, exist_ok=True)
        if os.path.lexists(link):
            link.unlink()
        os.symlink(include / relative, link)
    return found


def build_libshadow(rootfs: Path, runtime_dir: Path) -> int:
    """Symlink every shared object of the image's library dirs except glibc's into one dir."""
    shadow = runtime_dir / "libshadow"
    shadow.mkdir(exist_ok=True)
    count = 0
    for candidate in ("usr/local/lib", "usr/lib/x86_64-linux-gnu", "lib/x86_64-linux-gnu"):
        directory = rootfs / candidate
        if not directory.is_dir():
            continue
        for entry in sorted(directory.iterdir()):
            if ".so" not in entry.name or GLIBC_OBJECTS.match(entry.name):
                continue
            link = shadow / entry.name
            if os.path.lexists(link):
                continue
            os.symlink(resolve_in_root(rootfs, str(entry.relative_to(rootfs)), follow_last=True), link)
            count += 1
    return count


def find_image_python(rootfs: Path, config: dict[str, object]) -> str:
    """The image's default python3 (first PATH entry of its Env holding one), path kept in ROOTFS.

    A venv's bin/python3 is returned as is, not resolved, so the interpreter finds its pyvenv.cfg.
    """
    env = image_config_env(config)
    for directory in env.get("PATH", "/usr/local/bin:/usr/bin").split(":"):
        for name in ("python3", "python"):
            candidate = resolve_in_root(rootfs, directory, follow_last=True) / name
            if resolve_in_root(rootfs, str(candidate.relative_to(rootfs)), follow_last=True).is_file():
                return str(candidate)
    raise RuntimeError("no python3 on the image's PATH")


HOST_TREES = {"proc", "sys", "dev", "run", "tmp"}  # links into these mean the host's own


def relocate_python(rootfs: Path) -> dict[str, list[str]]:
    """Make the image's interpreters and venvs work from ROOTFS without chroot.

    - every absolute symlink points into ROOTFS (but those into /proc, /sys, /dev, /run, /tmp);
    - a venv's pyvenv.cfg ``home`` points into ROOTFS, its console scripts re-exec its interpreter there;
    - ``.pth`` lines and editable-install finders naming an absolute image path get the ROOTFS prefix.
    A plain interpreter needs nothing: it finds its stdlib relative to its own location.
    """
    changed: dict[str, list[str]] = {"venvs": [], "scripts": [], "pth": [], "finders": [], "symlinks": []}
    root = str(rootfs)
    # absolute symlinks (lib.so -> /opt/venv/..., /opt/rocm -> /opt/rocm-x) name image paths
    for directory, dirnames, filenames in os.walk(rootfs):
        for name in dirnames + filenames:
            link = os.path.join(directory, name)
            if not os.path.islink(link):
                continue
            target = os.readlink(link)
            if not target.startswith("/") or target.startswith(root) or target.split("/")[1] in HOST_TREES:
                continue
            os.unlink(link)
            os.symlink(root + target, link)
            changed["symlinks"].append(os.path.relpath(link, rootfs))
    for cfg in sorted(rootfs.glob("**/pyvenv.cfg")):
        if cfg.is_symlink() or "site-packages" in cfg.parts:
            continue
        lines = []
        for line in cfg.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.partition("=")
            value = value.strip()
            if sep and key.strip() in ("home", "executable") and value.startswith("/") and not value.startswith(root):
                line = f"{key.strip()} = {root}{value}"
            lines.append(line)
        cfg.write_text("\n".join(lines) + "\n", encoding="utf-8")
        changed["venvs"].append(str(cfg.parent.relative_to(rootfs)))
        # console scripts (#!/opt/venv/bin/python): re-exec through sh, which takes a path of any length
        quotes = b"'" * 3
        for script in sorted((cfg.parent / "bin").iterdir()):
            if script.is_symlink() or not script.is_file():
                continue
            with script.open("rb") as handle:
                first = handle.readline(4096)
            interpreter = first[2:].split(maxsplit=1)[0].decode("utf-8", "replace") if first.startswith(b"#!/") else ""
            if "python" not in interpreter or interpreter.startswith(root):
                continue
            body = script.read_bytes()[len(first):]
            header = b"#!/bin/sh\n" + quotes + b"exec' " + shell_quote(root + interpreter).encode()
            script.write_bytes(header + b' "$0" "$@"\n' + b"' " + quotes + b"\n" + body)
            changed["scripts"].append(str(script.relative_to(rootfs)))
    for site in [d for d in rootfs.glob("**/site-packages") if d.is_dir() and not d.is_symlink()] + [
        d for d in rootfs.glob("usr/**/dist-packages") if d.is_dir() and not d.is_symlink()
    ]:
        for pth in site.glob("*.pth"):
            text = pth.read_text(encoding="utf-8", errors="replace")
            lines = []
            for line in text.splitlines():
                stripped = line.strip()
                if stripped.startswith("/") and not stripped.startswith(root) and os.path.lexists(rootfs / stripped.lstrip("/")):
                    line = root + stripped
                lines.append(line)
            new = "\n".join(lines) + "\n"
            if new != text:
                pth.write_text(new, encoding="utf-8")
                changed["pth"].append(str(pth.relative_to(rootfs)))
        for finder in site.glob("__editable__*finder.py"):
            text = finder.read_text(encoding="utf-8")
            new = re.sub(
                r"(['\"])(/[^'\"]+)\1",
                lambda m: m.group(0)
                if m.group(2).startswith(root) or not os.path.lexists(rootfs / m.group(2).lstrip("/"))
                else m.group(1) + root + m.group(2) + m.group(1),
                text,
            )
            if new != text:
                finder.write_text(new, encoding="utf-8")
                changed["finders"].append(str(finder.relative_to(rootfs)))
    return changed


def write_python_shim(runtime_dir: Path) -> None:
    """bin/python: source runtime.env, then run the image's interpreter."""
    bin_dir = runtime_dir / "bin"
    bin_dir.mkdir(exist_ok=True)
    shim = bin_dir / "python"
    shim.write_text(
        "#!/bin/sh\n"
        f'. {shell_quote(str(runtime_dir / "runtime.env"))}\n'
        'exec "$RT_PYTHON" "$@"\n',
        encoding="utf-8",
    )
    shim.chmod(0o755)


def recorded_runtime(manifest_path: Path, identity: dict[str, object]) -> dict[str, object] | None:
    """The runtime.json at MANIFEST_PATH (None when absent), refused unless it records IDENTITY's values."""
    if not manifest_path.is_file():
        return None
    existing = json.loads(manifest_path.read_text(encoding="utf-8"))
    if tuple(existing.get(key) for key in identity) != tuple(identity.values()):
        raise RuntimeError(f"existing runtime provenance mismatch: {manifest_path}")
    return existing


def record_runtime(manifest_path: Path, plan: dict[str, object]) -> dict[str, object]:
    """Write PLAN as runtime.json, last, once the runtime is built."""
    plan["created_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
    plan["execute"] = True
    manifest_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    return plan


READY_FIELDS = (
    ("image", "image"),
    ("digest", "digest"),
    ("amd64_manifest", "manifest_digest"),
    ("config", "config_digest"),
)


def write_ready(runtime_dir: Path, record: dict[str, object]) -> Path:
    """Write RUNTIME/READY, the marker other jobs wait for, from the runtime.json RECORD of a complete image runtime.

    One `key value` line each: the image reference, its digest, the platform manifest and config digests, the layer
    count, the runtime.json's created_at, and the tool (`built_by`). Written after runtime.json (a runtime without
    READY may still be unpacking); a runtime.json written before READY existed gets it on the next run.
    """
    lines = [f"{key} {record.get(field)}" for key, field in READY_FIELDS]
    lines += [
        f"layers {len(record.get('layers') or [])}",
        f"created_at {record.get('created_at')}",
        "built_by serving/prepare_runtime.py --kind image --execute",
    ]
    ready = runtime_dir / "READY"
    tmp = runtime_dir / "READY.tmp"
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp.replace(ready)
    return ready


def resolve_image(args: argparse.Namespace, client: "Registry | None" = None) -> dict[str, object]:
    """--resolve-only: the image's manifest for --platform and its config, read from the registry; no layer."""
    ref = parse_image_ref(args.from_image)
    client = client or Registry(str(ref["registry"]), str(ref["repository"]))
    resolved = resolve_manifest(client, ref, args.platform)
    manifest = resolved.pop("manifest")
    assert isinstance(manifest, dict)
    config_digest = manifest["config"]["digest"]
    with client.open(f"/blobs/{config_digest}") as response:
        body = response.read()
    if "sha256:" + hashlib.sha256(body).hexdigest() != config_digest:
        raise RuntimeError(f"config blob {config_digest} read with another digest")
    config = json.loads(body)
    layers = manifest.get("layers") or []
    return {
        "schema_version": 1,
        "kind": "image-resolve",
        "image": args.from_image,
        "platform": args.platform,
        **resolved,
        "config_digest": config_digest,
        "layer_count": len(layers),
        "compressed_layer_bytes": sum(int(layer["size"]) for layer in layers),
        "created": config.get("created"),
        "image_labels": (config.get("config") or {}).get("Labels"),
        "image_config_env": (config.get("config") or {}).get("Env"),
    }


def prepare_image(args: argparse.Namespace) -> dict[str, object]:
    runtime_dir = args.unpack_to.resolve()
    manifest_path = runtime_dir / "runtime.json"
    ref = parse_image_ref(args.from_image)
    plan: dict[str, object] = {
        "schema_version": 1,
        "kind": "image",
        "engine": args.engine,
        "commit": args.commit,
        "image": args.from_image,
        "registry": ref["registry"],
        "repository": ref["repository"],
        "tag": ref["tag"],
        "digest": ref["digest"],
        "runtime_dir": str(runtime_dir),
        "execute": args.execute,
    }
    existing = recorded_runtime(manifest_path, {"kind": "image", "engine": args.engine, "image": args.from_image})
    if existing is not None:
        if args.execute and existing.get("execute") and not (runtime_dir / "READY").is_file():
            write_ready(runtime_dir, existing)
        return existing
    if not args.execute:
        return plan
    started = time.monotonic()
    client = Registry(str(ref["registry"]), str(ref["repository"]))
    resolved = resolve_manifest(client, ref, args.platform)
    manifest = resolved.pop("manifest")
    assert isinstance(manifest, dict)
    blobs = runtime_dir / "blobs"
    rootfs = runtime_dir / "rootfs"
    blobs.mkdir(parents=True, exist_ok=True)
    rootfs.mkdir(exist_ok=True)
    config_digest = manifest["config"]["digest"]
    client.blob(config_digest, blobs / config_digest.replace(":", "-"))
    config = json.loads((blobs / config_digest.replace(":", "-")).read_text(encoding="utf-8"))
    layers = []
    download_seconds = unpack_seconds = 0.0
    for layer in manifest["layers"]:
        path = blobs / layer["digest"].replace(":", "-")
        t0 = time.monotonic()
        client.blob(layer["digest"], path)
        t1 = time.monotonic()
        counts = apply_layer(path, rootfs)
        t2 = time.monotonic()
        download_seconds += t1 - t0
        unpack_seconds += t2 - t1
        layers.append({"digest": layer["digest"], "size": layer["size"], "media_type": layer.get("mediaType"), **counts})
        if not args.keep_blobs:
            path.unlink()
        print(f"layer {layer['digest']} {layer['size']} B: download {t1 - t0:.0f} s, unpack {t2 - t1:.0f} s", flush=True)
    python = find_image_python(rootfs, config)
    relocated = relocate_python(rootfs)
    shadowed = build_libshadow(rootfs, runtime_dir)
    include_shim = build_include_shim(rootfs, runtime_dir)
    (runtime_dir / "runtime.env").write_text(
        "\n".join(
            image_env(rootfs, config, runtime_dir, python, runtime_dir / "include-shim" if include_shim else None)
        )
        + "\n",
        encoding="utf-8",
    )
    write_python_shim(runtime_dir)
    plan.update(resolved)
    plan.update(
        {
            "config_digest": config_digest,
            "image_config_env": (config.get("config") or {}).get("Env"),
            "image_labels": (config.get("config") or {}).get("Labels"),
            "layers": layers,
            "image_python": python,
            "python": str(runtime_dir / "bin" / "python"),
            "env_file": str(runtime_dir / "runtime.env"),
            "libshadow_links": shadowed,
            "include_shim": include_shim,
            "relocated": relocated,
            "download_seconds": round(download_seconds, 1),
            "unpack_seconds": round(unpack_seconds, 1),
            "total_seconds": round(time.monotonic() - started, 1),
        }
    )
    record = record_runtime(manifest_path, plan)
    write_ready(runtime_dir, record)
    return record


# ---------------------------------------------------------------- venv / docker


def replace_tokens(value: str, substitutions: dict[str, str]) -> str:
    result = value
    for token, replacement in substitutions.items():
        result = result.replace("{" + token + "}", replacement)
    if "{" in result or "}" in result:
        raise ValueError(f"unresolved build-plan token: {value!r}")
    return result


def load_steps(path: Path, substitutions: dict[str, str]) -> list[list[str]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    steps = payload.get("steps")
    if not isinstance(steps, list) or not steps:
        raise ValueError("build plan must contain a non-empty steps list")
    result = []
    for step in steps:
        if (
            not isinstance(step, list)
            or not step
            or any(not isinstance(value, str) for value in step)
        ):
            raise ValueError("each build step must be a non-empty argv string list")
        result.append([replace_tokens(value, substitutions) for value in step])
    return result


def git_commit(worktree: Path) -> str:
    result = subprocess.run(
        ["git", "-C", str(worktree), "rev-parse", "HEAD"],
        check=True,
        text=True,
        capture_output=True,
    )
    return result.stdout.strip()


def run_logged(command: list[str], *, cwd: Path, log_dir: Path) -> None:
    stderr_log = log_dir / "build.stderr.log"
    start = stderr_log.stat().st_size if stderr_log.is_file() else 0
    with (
        (log_dir / "build.stdout.log").open("a", encoding="utf-8") as stdout,
        stderr_log.open("a", encoding="utf-8") as stderr,
    ):
        completed = subprocess.run(
            command,
            check=False,
            cwd=cwd,
            text=True,
            stdout=stdout,
            stderr=stderr,
        )
    if completed.returncode != 0:
        with stderr_log.open("rb") as log:
            log.seek(start)
            tail = log.read().decode("utf-8", "replace").strip().splitlines()[-20:]
        raise RuntimeError(
            f"build step {command!r} exited {completed.returncode}; its stderr ({stderr_log}) ends:\n"
            + "\n".join(tail)
        )


def prepare(args: argparse.Namespace) -> dict[str, object]:
    if args.kind == "image":
        return resolve_image(args) if getattr(args, "resolve_only", False) else prepare_image(args)
    worktree = args.worktree.resolve()
    if not worktree.is_dir():
        raise FileNotFoundError(worktree)
    actual_commit = git_commit(worktree)
    if actual_commit != args.commit:
        raise RuntimeError(f"worktree commit {actual_commit} != requested {args.commit}")
    runtime_dir = args.runtime_root.resolve() / f"{args.engine}-{args.commit[:12]}"
    manifest_path = runtime_dir / "runtime.json"
    plan: dict[str, object] = {
        "schema_version": 1,
        "kind": args.kind,
        "engine": args.engine,
        "commit": args.commit,
        "worktree": str(worktree),
        "runtime_dir": str(runtime_dir),
        "build_plan": str(args.build_plan.resolve()),
        "execute": args.execute,
    }
    existing = recorded_runtime(manifest_path, {"kind": args.kind, "engine": args.engine, "commit": args.commit})
    if existing is not None:
        return existing
    if not args.execute:
        return plan

    runtime_dir.mkdir(parents=True, exist_ok=False)
    if args.kind == "venv":
        if args.python is None:
            raise ValueError("--python is required for a venv runtime")
        run_logged(
            [str(args.python), "-m", "venv", str(runtime_dir / "venv")],
            cwd=worktree,
            log_dir=runtime_dir,
        )
        runtime_python = runtime_dir / "venv" / "bin" / "python"
        substitutions = {
            "python": str(runtime_python),
            "worktree": str(worktree),
            "runtime": str(runtime_dir),
        }
        steps = load_steps(args.build_plan, substitutions)
        for step in steps:
            run_logged(step, cwd=worktree, log_dir=runtime_dir)
        version = subprocess.run(
            [str(runtime_python), "--version"],
            check=True,
            text=True,
            capture_output=True,
        ).stdout.strip()
        plan.update({"python": str(runtime_python), "python_version": version, "steps": steps})
    else:
        if args.dockerfile is None or not args.dockerfile.is_file():
            raise ValueError("--dockerfile is required for a Docker runtime")
        tag = f"amd-tracking/{args.engine}:{args.commit[:12]}"
        build_command = [
            "docker",
            "build",
            "--file",
            str(args.dockerfile.resolve()),
            "--tag",
            tag,
            str(worktree),
        ]
        run_logged(build_command, cwd=worktree, log_dir=runtime_dir)
        inspect = subprocess.run(
            ["docker", "image", "inspect", "--format", "{{.Id}}", tag],
            check=True,
            text=True,
            capture_output=True,
        )
        image_id = inspect.stdout.strip()
        substitutions = {
            "image": image_id,
            "worktree": str(worktree),
            "runtime": str(runtime_dir),
        }
        steps = load_steps(args.build_plan, substitutions)
        for step in steps:
            run_logged(step, cwd=worktree, log_dir=runtime_dir)
        plan.update(
            {
                "dockerfile": str(args.dockerfile.resolve()),
                "image_tag": tag,
                "image_id": image_id,
                "build_command": build_command,
                "steps": steps,
            }
        )
    return record_runtime(manifest_path, plan)


def main() -> None:
    print(json.dumps(prepare(parse_args()), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
