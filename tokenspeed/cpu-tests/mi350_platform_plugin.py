"""pytest plugin (tokenspeed/cpu-tests): install cpu_standin's gfx950 stand-in in the pytest process at plugin
import (before any conftest imports tokenspeed_kernel): tokenspeed_kernel's platform from the owner fixture
`mi350_platform` (tokenspeed-kernel/test/conftest.py) and a Triton driver that answers target queries without
a device, so CPU tests import without one.

With CPU_TESTS_ASM_DIR=DIR set, every `tokenspeed_triton.compile` call a test makes (a compile test's own
builds, cache hits included) also writes the AMDGCN it returns to DIR/<test node id>.<n>.<kernel>.s (node id
with every character outside [A-Za-z0-9_.=-] replaced by '_', n the build's index in that test from 0), so two
trees' compile cases can be compared listing by listing with `compile_check.py compare`."""
import os
import re

import cpu_standin

cpu_standin.install()

_ASM_DIR = os.environ.get("CPU_TESTS_ASM_DIR")
_current = {"node": "", "n": 0}


def _wrap_compile(triton) -> None:
    original = triton.compile
    if getattr(original, "_cpu_tests_asm", False):
        return

    def compile(*args, **kwargs):
        compiled = original(*args, **kwargs)
        asm = getattr(compiled, "asm", {}).get("amdgcn")
        if asm is not None:
            name = getattr(getattr(compiled, "metadata", None), "name", "kernel")
            node = re.sub(r"[^A-Za-z0-9_.=-]", "_", _current["node"])
            path = os.path.join(_ASM_DIR, f"{node}.{_current['n']}.{name}.s")
            _current["n"] += 1
            with open(path, "w") as f:
                f.write(asm)
        return compiled

    compile._cpu_tests_asm = True
    triton.compile = compile


if _ASM_DIR:  # unset: no hook, so pytest runs exactly as without this option

    def pytest_runtest_setup(item):
        _current.update(node=item.nodeid, n=0)
        os.makedirs(_ASM_DIR, exist_ok=True)
        import tokenspeed_triton

        _wrap_compile(tokenspeed_triton)
