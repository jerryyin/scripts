"""sitecustomize (tokenspeed/cpu-tests, first on run_cpu_tests.sh's PYTHONPATH, which children inherit): with
CPU_TESTS_PLATFORM_STANDIN=1, install cpu_standin's gfx950 platform and Triton driver stand-in in this Python
process, so a test's child processes (servers, schedulers, workers) import tokenspeed_kernel without a device
as the pytest process does. Without the marker it does nothing of its own. Either way it then runs the
sitecustomize this file shadows (the next one on sys.path), so the interpreter's own setup is kept."""
import importlib.machinery
import importlib.util
import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
if os.environ.get("CPU_TESTS_PLATFORM_STANDIN") == "1":
    if _here not in sys.path:
        sys.path.insert(0, _here)
    import cpu_standin

    cpu_standin.install()

_spec = importlib.machinery.PathFinder.find_spec(
    "sitecustomize", [p for p in sys.path if os.path.abspath(p or os.curdir) != _here])
if _spec is not None and _spec.loader is not None:
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
