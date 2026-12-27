"""pytest plugin (tokenspeed/cpu-tests): install cpu_standin's gfx950 stand-in in the pytest process at plugin
import (before any conftest imports tokenspeed_kernel): tokenspeed_kernel's platform from the owner fixture
`mi350_platform` (tokenspeed-kernel/test/conftest.py) and a Triton driver that answers target queries without
a device, so CPU tests import without one.

With CPU_TESTS_ASM_DIR=DIR set, every compile a test makes also writes the AMDGCN it returns to
DIR/<test node id>.<n>.<kernel>.s (node id with every character outside [A-Za-z0-9_.=-] replaced by '_', n the
build's index in that test from 0), so two trees' compile cases can be compared listing by listing with
`compile_check.py compare`. A compile is a call of `tokenspeed_triton.compile` (a compile test's own builds,
Triton cache hits included) or of the compiler a JITFunction launches or warms up through (`JITFunction.warmup`,
the way the Gluon compile tests build): `jit.py` binds `tokenspeed_triton.compiler.compile` to each JITFunction's
`compile` attribute when the function is first bound to a device, so that name is wrapped before any test runs
and every JITFunction bound before (at import or collection) has its `compile` attribute wrapped too. A kernel
the process already holds in a JITFunction's in-memory cache is not compiled again and writes no listing. A
compile reached through two wrapped names (a wrapper calling another) writes one listing."""
import os
import re

import cpu_standin

cpu_standin.install()

_ASM_DIR = os.environ.get("CPU_TESTS_ASM_DIR")
_current = {"node": "", "n": 0, "depth": 0}


def _listing(original):
    """original (a compile function) wrapped to write each build's AMDGCN listing (once per outermost call)."""
    if getattr(original, "_cpu_tests_asm", False):
        return original
    wrapped = _wrappers.get(id(original))
    if wrapped is not None:
        return wrapped

    def compile(*args, **kwargs):
        _current["depth"] += 1
        try:
            compiled = original(*args, **kwargs)
        finally:
            _current["depth"] -= 1
        asm = getattr(compiled, "asm", {}).get("amdgcn") if _current["depth"] == 0 else None
        if asm is not None:
            name = getattr(getattr(compiled, "metadata", None), "name", "kernel")
            node = re.sub(r"[^A-Za-z0-9_.=-]", "_", _current["node"])
            path = os.path.join(_ASM_DIR, f"{node}.{_current['n']}.{name}.s")
            _current["n"] += 1
            with open(path, "w") as f:
                f.write(asm)
        return compiled

    compile._cpu_tests_asm = True
    compile._cpu_tests_original = original
    _wrappers[id(original)] = compile
    _keep.append(original)  # its id stays unique while the wrapper map holds it
    return compile


_wrappers = {}
_keep = []


def _wrap_compile(triton) -> None:
    """Wrap tokenspeed_triton.compile, tokenspeed_triton.compiler.compile (and runtime.jit's own binding of it,
    if any) and the compile attribute of every JITFunction already bound to a device; once per process."""
    import sys

    if getattr(triton, "_cpu_tests_asm_wrapped", False):
        return
    if callable(getattr(triton, "compile", None)):
        triton.compile = _listing(triton.compile)
    compiler = sys.modules.get(triton.__name__ + ".compiler")
    if compiler is None:
        try:
            import importlib

            compiler = importlib.import_module(triton.__name__ + ".compiler")
        except ImportError:
            compiler = None
    if compiler is not None and callable(getattr(compiler, "compile", None)):
        compiler.compile = _listing(compiler.compile)
    jit = sys.modules.get(triton.__name__ + ".runtime.jit")
    if jit is not None and callable(getattr(jit, "compile", None)):
        jit.compile = _listing(jit.compile)
    jit_function = getattr(jit, "JITFunction", None) if jit is not None else None
    if jit_function is not None:
        import gc

        for obj in gc.get_objects():
            # type(), not isinstance(): isinstance reads obj.__class__, which a deprecated module proxy answers
            # with a warning (torch.distributed.reduce_op's FutureWarning)
            if not issubclass(type(obj), jit_function):
                continue
            fn = vars(obj).get("compile")
            if callable(fn):
                obj.compile = _listing(fn)
    triton._cpu_tests_asm_wrapped = True


if _ASM_DIR:  # unset: no hook, so pytest runs exactly as without this option

    def pytest_runtest_setup(item):
        _current.update(node=item.nodeid, n=0)
        os.makedirs(_ASM_DIR, exist_ok=True)
        import tokenspeed_triton

        _wrap_compile(tokenspeed_triton)
