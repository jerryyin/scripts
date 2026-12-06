"""gfx950 platform stand-in for TokenSpeed code run without a device (tokenspeed/cpu-tests).

Four parts, all static answers that never open a device:
- platform(): tokenspeed_kernel's platform from the owner fixture `mi350_platform`
  ($TS_KERNEL_TEST/conftest.py, i.e. tokenspeed-kernel/test/conftest.py), evaluated from that file;
- StubDriver: a Triton driver that answers the target queries (hip / gfx950 / wave 64, device 0, stream 0)
  and nothing else. Anything that needs a device (loading a binary, a launcher, device properties) raises
  StandInError, an AttributeError naming the attribute, so a test that would launch a kernel fails loudly;
- the GPU memory query of TokenSpeed's ServerArgs (tokenspeed.runtime.utils.common.get_amdgpu_memory_capacity,
  which raises "No AMD GPU available" without a device): with no device, MI355X's capacity GPU_MEMORY_MIB
  (CPU_TESTS_GPU_MEMORY_MIB overrides it; ServerArgs only compares it with 25,000 MiB), else the real query;
- torch.cuda.is_current_stream_capturing (ROCm torch raises hipErrorNoDevice without a device): with no device
  False, as no capture can be underway, else the real query.

install() applies both whenever the modules are imported: right after `tokenspeed_kernel.platform` executes
the platform is overridden, and right after `tokenspeed_triton.runtime.driver` executes the stub is set active
(before anything asks Triton for its active driver, which would probe the HIP runtime); modules already
imported are patched at once. sitecustomize.py calls it in every Python process started with
CPU_TESTS_PLATFORM_STANDIN=1 and this directory on PYTHONPATH (run_cpu_tests.sh's children included);
mi350_platform_plugin.py calls it in the pytest process; compile_check.py calls apply_triton_driver() and
apply_platform() directly.
"""
from __future__ import annotations

import ast
import importlib
import importlib.abc
import importlib.machinery
import os
import pathlib
import sys

PLATFORM_MODULE = "tokenspeed_kernel.platform"
TRITON_DRIVER_MODULE = "tokenspeed_triton.runtime.driver"
TOKENSPEED_COMMON_MODULE = "tokenspeed.runtime.utils.common"
TORCH_CUDA_MODULE = "torch.cuda"
# MI355X: 288 GiB of HBM3E a GPU, in MiB (get_amdgpu_memory_capacity's unit)
GPU_MEMORY_MIB = 288 * 1024


class StandInError(AttributeError):
    pass


class StubDriver:
    """Triton driver stand-in: target queries only, never touches a device."""

    def __init__(self, arch: str = "gfx950", warp_size: int = 64):
        self.arch, self.warp_size = arch, warp_size

    def get_current_device(self):
        return 0

    def set_current_device(self, device):
        if device != 0:
            raise StandInError(f"cpu-tests stand-in Triton driver has device 0 only, not {device}")

    def get_current_stream(self, device=None):
        return 0

    def get_current_target(self):
        from tokenspeed_triton.backends.compiler import GPUTarget
        return GPUTarget("hip", self.arch, self.warp_size)

    def get_active_torch_device(self):
        import torch
        return torch.device("cpu")

    @staticmethod
    def is_active():
        return True

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        raise StandInError(f"cpu-tests stand-in Triton driver has no {name!r}: it needs a device "
                           "(run this test as a GPU job)")


def platform(conftest: str | os.PathLike | None = None):
    """The owner fixture mi350_platform's value, evaluated from conftest.py (default $TS_KERNEL_TEST's)."""
    path = pathlib.Path(conftest) if conftest else pathlib.Path(os.environ["TS_KERNEL_TEST"]) / "conftest.py"
    fn = next(n for n in ast.parse(path.read_text()).body
              if isinstance(n, ast.FunctionDef) and n.name == "mi350_platform")
    ret = next(n for n in fn.body if isinstance(n, ast.Return))
    from tokenspeed_kernel import platform as P
    return eval(compile(ast.Expression(ret.value), str(path), "eval"), {k: getattr(P, k) for k in dir(P)})


def _module(name: str):
    # by sys.modules: a package attribute can shadow its submodule (tokenspeed_triton.runtime.driver is
    # the DriverConfig instance, not the module)
    importlib.import_module(name)
    return sys.modules[name]


def apply_platform(module=None, conftest=None) -> None:
    (module or _module(PLATFORM_MODULE)).Platform.override(platform(conftest))


def apply_triton_driver(module=None) -> None:
    module = module or _module(TRITON_DRIVER_MODULE)
    if not isinstance(module.driver._active, StubDriver):
        module.driver.set_active(StubDriver())


def _no_device() -> bool:
    import torch
    return not torch.cuda.is_available()


def apply_gpu_memory(module=None) -> None:
    """ServerArgs' GPU memory query: MI355X's capacity (CPU_TESTS_GPU_MEMORY_MIB) when there is no device."""
    module = module or _module(TOKENSPEED_COMMON_MODULE)
    original = getattr(module, "get_amdgpu_memory_capacity", None)
    if original is None or getattr(original, "_cpu_tests_standin", False):
        return

    def get_amdgpu_memory_capacity(*args, **kwargs):
        if _no_device():
            return int(os.environ.get("CPU_TESTS_GPU_MEMORY_MIB") or GPU_MEMORY_MIB)
        return original(*args, **kwargs)

    get_amdgpu_memory_capacity._cpu_tests_standin = True
    module.get_amdgpu_memory_capacity = get_amdgpu_memory_capacity


def apply_stream_capturing(module=None) -> None:
    """torch.cuda.is_current_stream_capturing: False when there is no device (no capture can be underway)."""
    module = module or _module(TORCH_CUDA_MODULE)
    original = getattr(module, "is_current_stream_capturing", None)
    if original is None or getattr(original, "_cpu_tests_standin", False):
        return

    def is_current_stream_capturing():
        if not module.is_available():
            return False
        return original()

    is_current_stream_capturing._cpu_tests_standin = True
    module.is_current_stream_capturing = is_current_stream_capturing


class _Loader(importlib.abc.Loader):
    def __init__(self, loader, after):
        self.loader, self.after = loader, after

    def create_module(self, spec):
        return self.loader.create_module(spec)

    def exec_module(self, module):
        self.loader.exec_module(module)
        self.after(module)


class _AfterImport(importlib.abc.MetaPathFinder):
    """Runs a callback right after one of the named modules executes."""

    def __init__(self, after: dict):
        self.after = after

    def find_spec(self, name, path, target=None):
        if name not in self.after:
            return None
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        if spec is None or spec.loader is None:
            return None
        spec.loader = _Loader(spec.loader, self.after[name])
        return spec


def install() -> None:
    """Apply the platform, the Triton stub and the two device queries now for modules already imported, and on
    import otherwise."""
    after = {PLATFORM_MODULE: apply_platform, TRITON_DRIVER_MODULE: apply_triton_driver,
             TOKENSPEED_COMMON_MODULE: apply_gpu_memory, TORCH_CUDA_MODULE: apply_stream_capturing}
    for name, fn in after.items():
        if name in sys.modules:
            fn(sys.modules[name])
    if not any(isinstance(f, _AfterImport) for f in sys.meta_path):
        sys.meta_path.insert(0, _AfterImport(after))
