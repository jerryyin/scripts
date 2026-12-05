"""prepare_runtime.py --kind image's include shim: an image whose Python is multiarch (usr/include/python3.X/pyconfig.h
includes <x86_64-linux-gnu/python3.X/pyconfig.h>) gets RUNTIME/include-shim/x86_64-linux-gnu/python3.X linked to the
rootfs's headers and runtime.env puts the shim first on CPATH, so the image's gcc (which searches the host's
/usr/include) builds Triton's launcher for the image's Python; an image without such headers gets neither. No network."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_runtime  # noqa: E402


def rootfs_with_python(root: Path, multiarch: bool) -> Path:
    rootfs = root / "rootfs"
    include = rootfs / "usr" / "include"
    (include / "python3.14").mkdir(parents=True)
    (include / "python3.14" / "pyconfig.h").write_text("#include <x86_64-linux-gnu/python3.14/pyconfig.h>\n")
    if multiarch:
        (include / "x86_64-linux-gnu" / "python3.14").mkdir(parents=True)
        (include / "x86_64-linux-gnu" / "python3.14" / "pyconfig.h").write_text("#define SHIMMED 14\n")
    (rootfs / "root").mkdir()
    return rootfs


CONFIG = {"config": {"Env": ["PATH=/usr/local/bin:/usr/bin", "CPATH=/opt/inc"]}}


class IncludeShimTest(unittest.TestCase):
    def test_multiarch_headers_are_linked_and_put_first_on_cpath(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            runtime = Path(name)
            rootfs = rootfs_with_python(runtime, multiarch=True)
            found = prepare_runtime.build_include_shim(rootfs, runtime)
            self.assertEqual(found, ["x86_64-linux-gnu/python3.14"])
            link = runtime / "include-shim" / "x86_64-linux-gnu" / "python3.14"
            self.assertEqual(os.readlink(link), str(rootfs / "usr" / "include" / "x86_64-linux-gnu" / "python3.14"))
            self.assertEqual(prepare_runtime.build_include_shim(rootfs, runtime), found)  # idempotent
            lines = prepare_runtime.image_env(rootfs, CONFIG, runtime, "/py", runtime / "include-shim")
            env_file = runtime / "runtime.env"
            env_file.write_text("\n".join(lines) + "\n")
            cpath = subprocess.run(["bash", "-c", f". {env_file}; printf %s \"$CPATH\""], text=True,
                                   capture_output=True, check=True).stdout
            self.assertEqual(cpath, f"{runtime}/include-shim:{rootfs}/opt/inc")
            # a C compile of the image's pyconfig.h finds the multiarch header through CPATH
            source = runtime / "probe.c"
            source.write_text("#include <pyconfig.h>\nint probe(void) { return SHIMMED; }\n")
            done = subprocess.run(["cc", "-fsyntax-only", f"-I{rootfs}/usr/include/python3.14", str(source)],
                                  env={**os.environ, "CPATH": cpath}, text=True, capture_output=True)
            self.assertEqual(done.returncode, 0, done.stderr)

    def test_an_image_without_multiarch_headers_gets_no_shim(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            runtime = Path(name)
            rootfs = rootfs_with_python(runtime, multiarch=False)
            self.assertEqual(prepare_runtime.build_include_shim(rootfs, runtime), [])
            self.assertFalse((runtime / "include-shim").exists())
            with_none = prepare_runtime.image_env(rootfs, CONFIG, runtime, "/py", None)
            self.assertEqual(with_none, prepare_runtime.image_env(rootfs, CONFIG, runtime, "/py"))
            self.assertFalse(any("include-shim" in line for line in with_none))


if __name__ == "__main__":
    unittest.main()
