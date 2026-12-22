"""prepare_runtime.py --kind image writes RUNTIME/READY after runtime.json, and a rerun on a runtime recorded before READY
existed adds it (without a download): the marker other jobs wait for. No image, no network: a recorded runtime.json."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_runtime  # noqa: E402

IMAGE = "vllm/vllm-openai-rocm:t@sha256:" + "6" * 64


def args(runtime: Path, execute: bool = True) -> argparse.Namespace:
    return argparse.Namespace(kind="image", engine="vllm", commit=None, from_image=IMAGE, unpack_to=runtime,
                              platform="linux/amd64", keep_blobs=False, execute=execute, resolve_only=False)


class ReadyMarkerTest(unittest.TestCase):
    def record(self, runtime: Path) -> dict:
        record = {"schema_version": 1, "kind": "image", "engine": "vllm", "image": IMAGE, "digest": "sha256:" + "6" * 64,
                  "manifest_digest": "sha256:" + "c" * 64, "config_digest": "sha256:" + "a" * 64,
                  "layers": [{"digest": "sha256:1"}, {"digest": "sha256:2"}], "execute": True,
                  "created_at": "2026-12-22T06:10:01+00:00"}
        runtime.mkdir(parents=True)
        (runtime / "runtime.json").write_text(json.dumps(record))
        return record

    def test_rerun_adds_ready_to_a_recorded_runtime(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            runtime = Path(name) / "vllm-666666666666"
            self.record(runtime)
            prepare_runtime.prepare_image(args(runtime))
            lines = (runtime / "READY").read_text().splitlines()
            self.assertEqual(lines[:5], [f"image {IMAGE}", "digest sha256:" + "6" * 64,
                                         "amd64_manifest sha256:" + "c" * 64, "config sha256:" + "a" * 64, "layers 2"])
            self.assertEqual(lines[5], "created_at 2026-12-22T06:10:01+00:00")
            self.assertFalse((runtime / "READY.tmp").exists())

    def test_plan_only_writes_no_ready(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            runtime = Path(name) / "vllm-666666666666"
            self.record(runtime)
            prepare_runtime.prepare_image(args(runtime, execute=False))
            self.assertFalse((runtime / "READY").exists())


if __name__ == "__main__":
    unittest.main()
