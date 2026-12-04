"""prepare_runtime.py --kind image --resolve-only on a fake registry: index -> platform manifest -> config, no layer."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_runtime  # noqa: E402


def digest(body: bytes) -> str:
    return "sha256:" + hashlib.sha256(body).hexdigest()


class FakeRegistry:
    def __init__(self) -> None:
        self.config = json.dumps({"created": "2026-11-23T02:39:15Z", "config": {"Labels": {"l": "v"}, "Env": ["A=1"]}}).encode()
        self.manifest_body = json.dumps({"mediaType": "application/vnd.oci.image.manifest.v1+json",
                                         "config": {"digest": digest(self.config)},
                                         "layers": [{"digest": "sha256:" + "1" * 64, "size": 7},
                                                    {"digest": "sha256:" + "2" * 64, "size": 5}]}).encode()
        self.index = json.dumps({"mediaType": "application/vnd.oci.image.index.v1+json", "manifests": [
            {"digest": "sha256:" + "9" * 64, "platform": {"os": "linux", "architecture": "arm64"}},
            {"digest": digest(self.manifest_body), "platform": {"os": "linux", "architecture": "amd64"}}]}).encode()
        self.opened: list[str] = []

    def manifest(self, reference: str) -> tuple[bytes, str]:
        body = self.index if reference == "tag" else self.manifest_body
        return body, digest(body)

    def open(self, path: str, accept: str | None = None):
        self.opened.append(path)
        assert path == f"/blobs/{digest(self.config)}", path
        return contextlib.closing(io.BytesIO(self.config))


class ResolveOnlyTest(unittest.TestCase):
    def test_resolves_platform_manifest_and_config_without_layers(self) -> None:
        fake = FakeRegistry()
        args = argparse.Namespace(from_image="repo/image:tag", platform="linux/amd64")
        out = prepare_runtime.resolve_image(args, client=fake)
        self.assertEqual(out["index_digest"], digest(fake.index))
        self.assertEqual(out["manifest_digest"], digest(fake.manifest_body))
        self.assertEqual((out["layer_count"], out["compressed_layer_bytes"]), (2, 12))
        self.assertEqual((out["created"], out["image_labels"], out["image_config_env"]),
                         ("2026-11-23T02:39:15Z", {"l": "v"}, ["A=1"]))
        self.assertEqual(fake.opened, [f"/blobs/{digest(fake.config)}"])  # the config only, no layer blob

    def test_a_config_with_another_digest_is_refused(self) -> None:
        fake = FakeRegistry()
        good = fake.config
        fake.open = lambda path, accept=None: contextlib.closing(io.BytesIO(good + b" "))  # type: ignore[method-assign]
        with self.assertRaises(RuntimeError):
            prepare_runtime.resolve_image(argparse.Namespace(from_image="repo/image:tag", platform="linux/amd64"),
                                          client=fake)


if __name__ == "__main__":
    unittest.main()
