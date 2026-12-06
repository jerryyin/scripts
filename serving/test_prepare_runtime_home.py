"""prepare_runtime.py --kind image's runtime.env leaves HOME to the caller: the image's Env HOME is dropped, the image's
/root is RT_HOME, and sourcing the file keeps the caller's HOME, so users of one shared, read-only runtime never write
into it through ~. The env-file writer alone (image_env): no image, no network."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_runtime  # noqa: E402

CONFIG = {"config": {"Env": ["PATH=/usr/local/bin:/usr/bin", "HOME=/root", "CARGO_HOME=/root/.cargo",
                             "RUSTUP_HOME=/root/.rustup"]}}


class RuntimeEnvHomeTest(unittest.TestCase):
    def test_runtime_env_names_the_image_home_rt_home_and_keeps_the_callers_home(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            runtime = Path(name)
            rootfs = runtime / "rootfs"
            (rootfs / "root").mkdir(parents=True)
            lines = prepare_runtime.image_env(rootfs, CONFIG, runtime, "/py")
            self.assertFalse([line for line in lines if line.startswith("export HOME=")], lines)
            self.assertIn(f"export RT_HOME='{rootfs}/root'", lines)
            env_file = runtime / "runtime.env"
            env_file.write_text("\n".join(lines) + "\n")
            out = subprocess.run(["bash", "-c", f'. {env_file}; printf "%s\\n" "$HOME" "$RT_HOME" "$CARGO_HOME"'],
                                 env={"PATH": os.environ["PATH"], "HOME": "/caller/home"}, text=True,
                                 capture_output=True, check=True).stdout.splitlines()
            # the caller's HOME; the image's home as RT_HOME; a *_HOME of the image's Env still rewritten into rootfs
            self.assertEqual(out, ["/caller/home", f"{rootfs}/root", f"{rootfs}/root/.cargo"])


if __name__ == "__main__":
    unittest.main()
