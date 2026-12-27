"""Tests for run_cpu_tests.sh on a fake TokenSpeed tree (no GPU, no TokenSpeed needed)."""

import os
import subprocess
from pathlib import Path

RUN = Path(__file__).resolve().parent / "run_cpu_tests.sh"

PLATFORM = """
class Platform:
    current = None
    @classmethod
    def override(cls, value):
        cls.current = value
def make(name):
    return "platform:" + name
"""
CONFTEST = """
def mi350_platform():
    return make("mi350")
"""
KERNEL_TEST = """
import os
from tokenspeed_kernel import platform
def test_platform_from_owner_fixture():
    assert platform.Platform.current == "platform:mi350"
def test_device_open_refused():
    try:
        os.close(os.open("/dev/kfd", os.O_RDONLY))
        raise AssertionError("opened /dev/kfd")
    except PermissionError:
        pass
def test_switch():
    assert os.environ.get("TOKENSPEED_X", "0") in ("0", "1")
    assert os.environ.get("FAIL_ME") != "1"
"""
PASS = "def test_ok():\n    pass\n"
# Triton's driver module as in tokenspeed_triton: with no device no backend is active
TRITON_DRIVER = """
class DriverConfig:
    def __init__(self):
        self._active = None
    @property
    def active(self):
        if self._active is None:
            raise RuntimeError("0 active drivers ([]). There should only be one.")
        return self._active
    def set_active(self, d):
        self._active = d
driver = DriverConfig()
"""
TRITON_COMPILER = """
from collections import namedtuple
GPUTarget = namedtuple("GPUTarget", "backend arch warp_size")
"""
CHILD = """
import subprocess, sys
CODE = (
    "from tokenspeed_kernel import platform\\n"
    "from tokenspeed_triton.runtime.driver import driver\\n"
    "d = driver.active\\n"
    "assert not hasattr(d, 'utils')\\n"
    "print(platform.Platform.current, d.get_current_target().arch)\\n")
def test_child_process_sees_the_stand_in():
    out = subprocess.run([sys.executable, "-c", CODE], capture_output=True, text=True, check=True).stdout
    assert out.split() == ["platform:mi350", "gfx950"]
"""


# tokenspeed_triton.compile as a compile test calls it: returns the build's AMDGCN and kernel name
TRITON_INIT = """
import types
def compile(source, target=None, options=None):
    return types.SimpleNamespace(asm={"amdgcn": "v_add " + source}, metadata=types.SimpleNamespace(name=source))
"""
COMPILE_TEST = """
import pytest
import tokenspeed_triton as triton
@pytest.mark.parametrize("rows", [1, 6])
def test_build(rows):
    triton.compile("k1")
    triton.compile(f"k2_{rows}")
"""


PARAM = """
import pytest
@pytest.mark.parametrize("x", [1, 2], ids=["1", "2"])
def test_p(x):
    assert x
"""


def fake_tree(root: Path, packages=False) -> Path:
    files = {
        "tokenspeed-kernel/python/tokenspeed_kernel/__init__.py": "",
        "tokenspeed-kernel/python/tokenspeed_kernel/platform.py": PLATFORM,
        "tokenspeed-kernel/test/conftest.py": CONFTEST,
        "tokenspeed-kernel/test/amd/ops/moe/test_gluon_petit.py": KERNEL_TEST,
        "tokenspeed-kernel/test/amd/ops/moe/test_gluon_petit_variants.py": PASS,
        "test/runtime/test_gluon_petit_backend.py": PASS,
        "test/runtime/test_deepseek_v4_config.py": PASS,
        "test/runtime/test_child_process.py": CHILD,
        "test/runtime/test_compile_listing.py": COMPILE_TEST,
        "python/tokenspeed_triton/__init__.py": TRITON_INIT,
        "python/tokenspeed_triton/backends/__init__.py": "",
        "python/tokenspeed_triton/backends/compiler.py": TRITON_COMPILER,
        # as in tokenspeed_triton: the package attribute `driver` shadows the submodule
        "python/tokenspeed_triton/runtime/__init__.py": "from .driver import driver\n",
        "python/tokenspeed_triton/runtime/driver.py": TRITON_DRIVER,
    }
    if packages:  # as in TokenSpeed: both test trees are packages named `test`
        files.update({"test/__init__.py": "", "test/runtime/__init__.py": "",
                      "tokenspeed-kernel/test/__init__.py": "",
                      "test/runtime/test_param.py": PARAM,
                      # what the unquoted node ID test_p[1] would glob to
                      "test/runtime/test_param.py::test_p1": ""})
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    return root


def python_env(*paths):
    """This environment without the runner's marker, PYTHONPATH = paths."""
    env = {k: v for k, v in os.environ.items() if k != "CPU_TESTS_PLATFORM_STANDIN"}
    env["PYTHONPATH"] = ":".join(str(p) for p in paths)
    return env


def run(tmp_path, *sets, only=None):
    tree = fake_tree(tmp_path / "tree", packages=only is not None)
    env = dict(os.environ, NO_GPU_CACHE=str(tmp_path / "cache"))
    if only is not None:
        env["CPU_TESTS_ONLY"] = only
    return subprocess.run([str(RUN), str(tree), *sets], capture_output=True, text=True, env=env,
                          cwd=tree)


def test_each_switch_set_runs_kernel_and_backend_tests(tmp_path):
    r = run(tmp_path, "OFF", "TOKENSPEED_X=1")
    assert r.returncode == 0, r.stdout + r.stderr
    lines = r.stdout.strip().split("\n")
    assert lines[0].startswith("[OFF] kernel CPU set: 4 passed") and "backend: 1 passed" in lines[0]
    assert lines[1].startswith("[TOKENSPEED_X=1] kernel CPU set: 4 passed")
    assert lines[2].startswith("[OFF] test_deepseek_v4_config.py: 1 passed")
    assert "BLOCKED open /dev/kfd" in (tmp_path / "cache" / "blocked.log").read_text()


def test_a_failing_set_fails_the_run(tmp_path):
    r = run(tmp_path, "OFF", "FAIL_ME=1")
    assert r.returncode == 1
    assert "FAILED" in r.stdout.split("\n")[1] and "1 failed" in r.stdout.split("\n")[1]


def test_switch_sets_are_required(tmp_path):
    r = run(tmp_path)
    assert r.returncode == 2 and "SWITCH_SET" in r.stderr


KERNEL_FILE = "tokenspeed-kernel/test/amd/ops/moe/test_gluon_petit.py"
NODE = "test/runtime/test_param.py::test_p[1]"


def test_only_runs_the_named_paths_per_set_and_directory(tmp_path):
    r = run(tmp_path, "OFF", "FAIL_ME=1",
            only=f"{KERNEL_FILE} test/runtime/test_deepseek_v4_config.py {NODE} -rs")
    lines = r.stdout.strip().split("\n")
    assert r.returncode == 1 and len(lines) == 4, r.stdout + r.stderr
    assert lines[0].startswith(f"[OFF] {KERNEL_FILE}: 3 passed") and "exit" not in lines[0]
    # two `test` packages in one pytest would collide; the node ID is passed unglobbed
    assert lines[1].startswith(f"[OFF] test/runtime/test_deepseek_v4_config.py {NODE}: 2 passed")
    assert lines[2].startswith("[FAIL_ME=1] ") and "1 failed, 2 passed" in lines[2]
    assert lines[2].endswith("(exit 1)") and lines[3].startswith("[FAIL_ME=1] test/runtime/")
    assert "kernel CPU set" not in r.stdout


def test_only_reads_every_line_of_a_multi_line_list(tmp_path):
    """CPU_TESTS_ONLY's words split at newlines too: a list written one path a line runs every path and option, as
    the same list on one line does (`read -a` alone read only the first line)."""
    r = run(tmp_path, "OFF", only=f"{KERNEL_FILE}\ntest/runtime/test_deepseek_v4_config.py\n  {NODE}\n-rs\n")
    lines = r.stdout.strip().split("\n")
    assert r.returncode == 0 and len(lines) == 2, r.stdout + r.stderr
    assert lines[0].startswith(f"[OFF] {KERNEL_FILE}: 3 passed")
    assert lines[1].startswith(f"[OFF] test/runtime/test_deepseek_v4_config.py {NODE}: 2 passed")
    r = run(tmp_path, "OFF", only=f"test/runtime/test_deepseek_v4_config.py\ntest/runtime/test_nope.py")
    assert r.returncode == 2 and "test/runtime/test_nope.py not in" in r.stderr

def test_per_file_runs_each_named_path_in_its_own_pytest(tmp_path):
    """CPU_TESTS_PER_FILE=1: one pytest and one summary line per set and named path (round 0012's r12-ct-ts ran the
    script 26 times per tree for per-file counts)."""
    tree = fake_tree(tmp_path / "tree", packages=True)
    env = dict(os.environ, NO_GPU_CACHE=str(tmp_path / "cache"), CPU_TESTS_PER_FILE="1",
               CPU_TESTS_ONLY=f"{KERNEL_FILE} test/runtime/test_deepseek_v4_config.py {NODE} -rs")
    r = subprocess.run([str(RUN), str(tree), "OFF"], capture_output=True, text=True, env=env, cwd=tree)
    lines = r.stdout.strip().split("\n")
    assert r.returncode == 0 and len(lines) == 3, r.stdout + r.stderr
    assert lines[0].startswith(f"[OFF] {KERNEL_FILE}: 3 passed")
    assert lines[1].startswith("[OFF] test/runtime/test_deepseek_v4_config.py: 1 passed")
    assert lines[2].startswith(f"[OFF] {NODE}: 1 passed")
    env["CPU_TESTS_PER_FILE"] = "yes"
    r = subprocess.run([str(RUN), str(tree), "OFF"], capture_output=True, text=True, env=env, cwd=tree)
    assert r.returncode == 2 and "CPU_TESTS_PER_FILE: 0 or 1" in r.stderr


def test_only_a_missing_path_exits_2_before_running(tmp_path):
    r = run(tmp_path, "OFF", only="test/runtime/test_deepseek_v4_config.py test/runtime/test_nope.py::t")
    assert r.returncode == 2 and r.stdout == "", r.stdout
    assert "test/runtime/test_nope.py not in" in r.stderr
    r = run(tmp_path, "OFF", only="-x")
    assert r.returncode == 2 and "names no test path" in r.stderr


def test_only_collect_lists_the_node_ids_and_a_normal_run_keeps_its_summary(tmp_path):
    r = run(tmp_path, "OFF", only=f"{KERNEL_FILE} {NODE} --collect-only")
    assert r.returncode == 0, r.stdout + r.stderr
    kernel, top = r.stdout.split("\n[OFF] ")
    assert kernel.split("\n") == [
        f"[OFF] {KERNEL_FILE}: test/amd/ops/moe/test_gluon_petit.py::test_platform_from_owner_fixture",
        "test/amd/ops/moe/test_gluon_petit.py::test_device_open_refused",
        "test/amd/ops/moe/test_gluon_petit.py::test_switch",
        kernel.split("\n")[-1]]
    assert kernel.split("\n")[-1].startswith("3 tests collected")
    assert top.startswith(f"{NODE}: {NODE}\n1 test collected"), top
    r = run(tmp_path, "OFF", only=KERNEL_FILE)
    assert r.stdout.startswith(f"[OFF] {KERNEL_FILE}: 3 passed") and r.stdout.count("\n") == 1, r.stdout


def test_an_all_skipped_file_keeps_its_summary(tmp_path):
    tree = fake_tree(tmp_path / "tree")
    (tree / "test/runtime/test_all_skipped.py").write_text(
        "import pytest\n\n\n@pytest.mark.skip(reason='needs a device')\ndef test_x():\n    pass\n")
    env = dict(os.environ, NO_GPU_CACHE=str(tmp_path / "cache"), CPU_TESTS_ONLY="test/runtime/test_all_skipped.py")
    r = subprocess.run([str(RUN), str(tree), "OFF"], capture_output=True, text=True, env=env, cwd=tree)
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.startswith("[OFF] test/runtime/test_all_skipped.py: 1 skipped"), r.stdout


def test_a_module_level_skip_is_no_tests_ran_not_a_failure(tmp_path):
    """A file that skips itself at module level (pytest status 5, e.g. TokenSpeed 2e1079b7's
    test_gluon_petit_live_rows.py without a CDNA4 GPU) passes with "(no tests ran)", alone and in its own pytest
    (CPU_TESTS_PER_FILE=1); status 5 with every test deselected or none collected still fails the run."""
    tree = fake_tree(tmp_path / "tree")
    (tree / "test/runtime/test_module_skip.py").write_text(
        "import pytest\n\npytest.skip('needs a CDNA4 GPU', allow_module_level=True)\n\n\ndef test_x():\n    pass\n")
    (tree / "test/runtime/test_empty.py").write_text("")
    env = dict(os.environ, NO_GPU_CACHE=str(tmp_path / "cache"),
               CPU_TESTS_ONLY="test/runtime/test_module_skip.py test/runtime/test_deepseek_v4_config.py",
               CPU_TESTS_PER_FILE="1")
    r = subprocess.run([str(RUN), str(tree), "OFF"], capture_output=True, text=True, env=env, cwd=tree)
    lines = r.stdout.strip().split("\n")
    assert r.returncode == 0 and len(lines) == 2, r.stdout + r.stderr
    assert lines[0].startswith("[OFF] test/runtime/test_module_skip.py: 1 skipped")
    assert lines[0].rstrip().endswith("(no tests ran)") and "exit" not in lines[0], lines[0]
    assert lines[1].startswith("[OFF] test/runtime/test_deepseek_v4_config.py: 1 passed")
    for only in ("test/runtime/test_deepseek_v4_config.py -knothing", "test/runtime/test_empty.py"):
        env.update(CPU_TESTS_ONLY=only, CPU_TESTS_PER_FILE="0")
        r = subprocess.run([str(RUN), str(tree), "OFF"], capture_output=True, text=True, env=env, cwd=tree)
        assert r.returncode == 1 and r.stdout.rstrip().endswith("(exit 5)"), r.stdout + r.stderr
        assert "no tests ran)" not in r.stdout.replace("(exit 5)", "")


def test_an_all_xfailed_file_keeps_its_summary(tmp_path):
    tree = fake_tree(tmp_path / "tree")
    (tree / "test/runtime/test_all_xfailed.py").write_text(
        "import pytest\n\n\n@pytest.mark.xfail(reason='known')\ndef test_x():\n    assert False\n\n\n"
        "@pytest.mark.xfail(reason='known')\ndef test_y():\n    assert False\n")
    env = dict(os.environ, NO_GPU_CACHE=str(tmp_path / "cache"), CPU_TESTS_ONLY="test/runtime/test_all_xfailed.py")
    r = subprocess.run([str(RUN), str(tree), "OFF"], capture_output=True, text=True, env=env, cwd=tree)
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.startswith("[OFF] test/runtime/test_all_xfailed.py: 2 xfailed"), r.stdout


def test_child_processes_get_the_platform_and_triton_stand_in(tmp_path):
    r = run(tmp_path, "OFF", only="test/runtime/test_child_process.py")
    assert r.returncode == 0 and "[OFF] test/runtime/test_child_process.py: 1 passed" in r.stdout, r.stdout + r.stderr


def test_asm_dir_writes_each_compile_listing_of_each_test(tmp_path):
    tree = fake_tree(tmp_path / "tree")
    asm = tmp_path / "asm"
    env = dict(os.environ, NO_GPU_CACHE=str(tmp_path / "cache"), CPU_TESTS_ASM_DIR=str(asm),
               CPU_TESTS_ONLY="test/runtime/test_compile_listing.py")
    r = subprocess.run([str(RUN), str(tree), "OFF"], capture_output=True, text=True, env=env, cwd=tree)
    assert r.returncode == 0 and "2 passed" in r.stdout, r.stdout + r.stderr
    node = "test_runtime_test_compile_listing.py__test_build_"
    assert sorted(p.name for p in asm.iterdir()) == [
        f"{node}1_.0.k1.s", f"{node}1_.1.k2_1.s", f"{node}6_.0.k1.s", f"{node}6_.1.k2_6.s"]
    assert (asm / f"{node}6_.1.k2_6.s").read_text() == "v_add k2_6"
    env.pop("CPU_TESTS_ASM_DIR")
    r = subprocess.run([str(RUN), str(tree), "OFF"], capture_output=True, text=True, env=env, cwd=tree)
    assert r.returncode == 0 and len(list(asm.iterdir())) == 4, r.stdout + r.stderr


# tokenspeed_triton as a Gluon compile test reaches its compiler: the package's compile calls the compiler package's
# (two wrapped names, one build), and jit.py's JITFunction binds `compiler.compile` to its `compile` attribute when it
# is first bound to a device (create_binder), then warmup compiles through that attribute, cached in memory
GLUON_TRITON_INIT = """
from . import compiler as _compiler
def compile(src, target=None, options=None):
    return _compiler.compile(src, target=target, options=options)
"""
GLUON_COMPILER_INIT = "from .compiler import compile\n"
GLUON_COMPILER = """
import types
def compile(src, target=None, options=None):
    return types.SimpleNamespace(asm={"amdgcn": "v_mfma " + src}, metadata=types.SimpleNamespace(name=src))
"""
GLUON_JIT = """
class JITFunction:
    def __init__(self, fn):
        self.fn, self.cache = fn, {}
    def create_binder(self):
        from ..compiler import compile
        self.compile = compile
    def warmup(self, *args, grid=None):
        if args in self.cache:
            return self.cache[args]
        if "compile" not in vars(self):
            self.create_binder()
        k = self.compile(self.fn.__name__ + "_" + "_".join(map(str, args)))
        self.cache[args] = k
        return k
class GluonJITFunction(JITFunction):
    pass
def jit(fn):
    return GluonJITFunction(fn)
"""
GLUON_TEST = """
import tokenspeed_triton as triton
from tokenspeed_triton.runtime.jit import jit
@jit
def early(x):
    pass
@jit
def late(x):
    pass
early.warmup(0)  # bound to the device at collection, before the plugin's first test setup
def test_warmup_compiles():
    assert late.warmup(1).asm["amdgcn"] == "v_mfma late_1"
    late.warmup(1)  # the in-memory cache: no compile, no listing
    early.warmup(2, grid=(1,))
    triton.compile("direct")
"""


def test_asm_dir_writes_the_listing_of_a_gluon_warmup_compile(tmp_path):
    """r2-woa: CPU_TESTS_ASM_DIR wrote no listing for the Gluon compile tests, which build with JITFunction.warmup:
    jit.py binds tokenspeed_triton.compiler.compile to the JITFunction, not tokenspeed_triton.compile. The plugin
    wraps that name before the first test, and the compile attribute of a JITFunction already bound (at
    collection); a build reached through both wrapped names writes one listing; an in-memory cache hit none."""
    tree = fake_tree(tmp_path / "tree")
    for rel, text in {"python/tokenspeed_triton/__init__.py": GLUON_TRITON_INIT,
                      "python/tokenspeed_triton/compiler/__init__.py": GLUON_COMPILER_INIT,
                      "python/tokenspeed_triton/compiler/compiler.py": GLUON_COMPILER,
                      "python/tokenspeed_triton/runtime/jit.py": GLUON_JIT,
                      "test/runtime/test_gluon_warmup.py": GLUON_TEST}.items():
        (tree / rel).parent.mkdir(parents=True, exist_ok=True)
        (tree / rel).write_text(text)
    asm = tmp_path / "asm"
    env = dict(os.environ, NO_GPU_CACHE=str(tmp_path / "cache"), CPU_TESTS_ASM_DIR=str(asm),
               CPU_TESTS_ONLY="test/runtime/test_gluon_warmup.py")
    r = subprocess.run([str(RUN), str(tree), "OFF"], capture_output=True, text=True, env=env, cwd=tree)
    assert r.returncode == 0 and "1 passed" in r.stdout, r.stdout + r.stderr
    node = "test_runtime_test_gluon_warmup.py__test_warmup_compiles"
    assert sorted(p.name for p in asm.iterdir()) == [
        f"{node}.0.late_1.s", f"{node}.1.early_2.s", f"{node}.2.direct.s"]
    assert (asm / f"{node}.1.early_2.s").read_text() == "v_mfma early_2"


def test_asm_dir_keeps_each_switch_sets_listings_apart(tmp_path):
    tree = fake_tree(tmp_path / "tree")
    asm = tmp_path / "asm"
    env = dict(os.environ, NO_GPU_CACHE=str(tmp_path / "cache"), CPU_TESTS_ASM_DIR=str(asm),
               CPU_TESTS_ONLY="test/runtime/test_compile_listing.py")
    r = subprocess.run([str(RUN), str(tree), "OFF", "TS_A=1 TS_B=x/y"], capture_output=True, text=True,
                       env=env, cwd=tree)
    assert r.returncode == 0 and r.stdout.count("2 passed") == 2, r.stdout + r.stderr
    assert sorted(p.name for p in asm.iterdir()) == ["OFF", "TS_A=1_TS_B=x_y"]
    assert all(len(list((asm / d).iterdir())) == 4 for d in ("OFF", "TS_A=1_TS_B=x_y"))


def test_sitecustomize_needs_the_marker_and_runs_the_one_it_shadows(tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    (other / "sitecustomize.py").write_text("import builtins\nbuiltins.CHAINED = True\n")
    code = ("import builtins, sys\n"
            "print(getattr(builtins, 'CHAINED', False), any(type(f).__name__ == '_AfterImport' for f in sys.meta_path))")
    base = python_env(RUN.parent, other)
    for marker, want in ((None, "True False"), ("1", "True True")):
        env = dict(base, **({"CPU_TESTS_PLATFORM_STANDIN": marker} if marker else {}))
        out = subprocess.run(["python3", "-c", code], capture_output=True, text=True, env=env, check=True)
        assert out.stdout.strip() == want, out.stdout + out.stderr


def test_stub_driver_answers_target_queries_only():
    import sys
    sys.path.insert(0, str(RUN.parent))
    import cpu_standin
    d = cpu_standin.StubDriver()
    assert (d.get_current_device(), d.get_current_stream(), d.is_active()) == (0, 0, True)
    for name in ("utils", "launcher_cls", "get_benchmarker"):
        assert not hasattr(d, name)
    try:
        d.utils
        raise AssertionError("stub driver has utils")
    except cpu_standin.StandInError as e:
        assert "needs a device" in str(e)


def test_apply_triton_driver_finds_the_module_behind_the_package_attribute(tmp_path):
    tree = fake_tree(tmp_path / "tree")
    code = ("import cpu_standin\n"
            "cpu_standin.apply_triton_driver()\n"
            "from tokenspeed_triton.runtime import driver\n"
            "print(driver.active.get_current_target().arch)")
    out = subprocess.run(["python3", "-c", code], capture_output=True, text=True, env=python_env(RUN.parent, tree / "python"))
    assert out.returncode == 0 and out.stdout.strip() == "gfx950", out.stdout + out.stderr


SCRIPT = """
import os, sys
from tokenspeed_kernel import platform
open(sys.argv[1], "w").write(" ".join([os.getcwd(), os.environ.get("TOKENSPEED_X", "-"), *sys.argv[2:]]))
try:
    os.close(os.open("/dev/kfd", os.O_RDONLY))
    sys.exit(3)
except PermissionError:
    sys.exit(0 if os.environ.get("FAIL_ME") != "1" else 1)
"""


def test_script_runs_a_file_per_set_from_its_directory(tmp_path):
    tree = fake_tree(tmp_path / "tree")
    rel = "tokenspeed-kernel/test/amd/ops/moe/script_mode.py"
    (tree / rel).write_text(SCRIPT)
    out = tmp_path / "out.txt"
    env = dict(os.environ, NO_GPU_CACHE=str(tmp_path / "cache"),
               CPU_TESTS_SCRIPT=f"{rel} {out} --flag value")
    r = subprocess.run([str(RUN), str(tree), "TOKENSPEED_X=1", "FAIL_ME=1"], capture_output=True,
                       text=True, env=env, cwd=tmp_path)
    lines = r.stdout.strip().split("\n")
    assert r.returncode == 1, r.stdout + r.stderr
    assert lines[0] == f"[TOKENSPEED_X=1] {rel} {out} --flag value: exit 0"
    assert lines[1] == f"[FAIL_ME=1] {rel} {out} --flag value: exit 1"
    # the last set wrote it: run from the file's directory, the set's variables, the args
    assert out.read_text() == f"{(tree / rel).parent} - --flag value"
    env["CPU_TESTS_SCRIPT"] = "tokenspeed-kernel/nope.py"
    r = subprocess.run([str(RUN), str(tree), "OFF"], capture_output=True, text=True, env=env)
    assert r.returncode == 2 and "not in" in r.stderr


def test_script_reads_every_line_of_its_words(tmp_path):
    """CPU_TESTS_SCRIPT's path and arguments split at newlines too, as on one line."""
    tree = fake_tree(tmp_path / "tree")
    rel = "tokenspeed-kernel/test/amd/ops/moe/script_mode.py"
    (tree / rel).write_text(SCRIPT)
    out = tmp_path / "out.txt"
    env = dict(os.environ, NO_GPU_CACHE=str(tmp_path / "cache"), CPU_TESTS_SCRIPT=f"{rel}\n{out}\n--flag\nvalue\n")
    r = subprocess.run([str(RUN), str(tree), "TOKENSPEED_X=1"], capture_output=True, text=True, env=env,
                       cwd=tmp_path)
    assert r.returncode == 0 and r.stdout.strip() == f"[TOKENSPEED_X=1] {rel} {out} --flag value: exit 0", r.stdout
    assert out.read_text() == f"{(tree / rel).parent} 1 --flag value"

MODULE = """
import os, sys
from tokenspeed_kernel import platform
print("module", os.getcwd(), os.environ.get("TOKENSPEED_X", "-"), *sys.argv[1:])
try:
    os.close(os.open("/dev/kfd", os.O_RDONLY))
    sys.exit(3)
except PermissionError:
    sys.exit(0 if os.environ.get("FAIL_ME") != "1" else 1)
"""


def test_module_runs_python_m_per_set_from_the_tree(tmp_path):
    """CPU_TESTS_MODULE runs `python3 -m MODULE ARG...` per set from TREE, under no-gpu-run, the module found on
    the tree's PYTHONPATH; its output passes through before each set's exit line."""
    tree = fake_tree(tmp_path / "tree")
    (tree / "tokenspeed-kernel/python/tokenspeed_kernel/probe_mode.py").write_text(MODULE)
    env = dict(os.environ, NO_GPU_CACHE=str(tmp_path / "cache"),
               CPU_TESTS_MODULE="tokenspeed_kernel.probe_mode a:TABLE\n--probes")
    r = subprocess.run([str(RUN), str(tree), "TOKENSPEED_X=1", "FAIL_ME=1"], capture_output=True,
                       text=True, env=env, cwd=tmp_path)
    lines = r.stdout.strip().split("\n")
    assert r.returncode == 1, r.stdout + r.stderr
    assert lines == [f"module {tree} 1 a:TABLE --probes",
                     "[TOKENSPEED_X=1] -m tokenspeed_kernel.probe_mode a:TABLE --probes: exit 0",
                     f"module {tree} - a:TABLE --probes",
                     "[FAIL_ME=1] -m tokenspeed_kernel.probe_mode a:TABLE --probes: exit 1"], lines


def test_log_dir_keeps_each_pytests_whole_output(tmp_path):
    tree = fake_tree(tmp_path / "tree")
    env = dict(os.environ, NO_GPU_CACHE=str(tmp_path / "cache"), CPU_TESTS_LOG=str(tmp_path / "logs"))
    r = subprocess.run([str(RUN), str(tree), "FAIL_ME=1"], capture_output=True, text=True, env=env)
    assert r.returncode == 1
    logs = sorted((tmp_path / "logs").iterdir())
    assert len(logs) == 3, logs  # kernel set, backend, test_deepseek_v4_config.py
    kernel = next(p for p in logs if "test_gluon_petit.py" in p.name)
    assert "AssertionError" in kernel.read_text() and "1 failed" in kernel.read_text()


def test_select_passes_a_k_expression_with_spaces_to_every_pytest(tmp_path):
    """r2-port-attn-fix, r2-eplb-dev2: CPU_TESTS_ONLY splits on whitespace, so a -k expression with spaces could
    not be passed."""
    tree = fake_tree(tmp_path / "tree", packages=True)
    env = dict(os.environ, NO_GPU_CACHE=str(tmp_path / "cache"), CPU_TESTS_ONLY="test/runtime/test_param.py",
               CPU_TESTS_SELECT="test_p and not 2")
    r = subprocess.run([str(RUN), str(tree), "OFF"], capture_output=True, text=True, env=env, cwd=tree)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "1 passed" in r.stdout and "1 deselected" in r.stdout, r.stdout


def test_usage_prints_the_whole_header(tmp_path):
    r = subprocess.run([str(RUN)], capture_output=True, text=True)
    assert r.returncode == 2
    assert "CPU_TESTS_SELECT" in r.stderr and "run them as a GPU job" in r.stderr
    assert "set -euo pipefail" not in r.stderr


def test_log_dir_keeps_one_log_per_file_under_a_long_switch_set(tmp_path):
    """r2c-woa-fix: with CPU_TESTS_PER_FILE=1 under a four-switch set, the log names were cut at 200 characters
    before the part naming the file, and each file's log overwrote the one before."""
    tree = fake_tree(tmp_path / "tree", packages=True)
    long_set = " ".join(f"TOKENSPEED_DSV41_A_LONG_SWITCH_NAME_{i}=1" for i in range(6))
    assert len(long_set) > 200
    env = dict(os.environ, NO_GPU_CACHE=str(tmp_path / "cache"), CPU_TESTS_LOG=str(tmp_path / "logs"),
               CPU_TESTS_PER_FILE="1",
               CPU_TESTS_ONLY="test/runtime/test_gluon_petit_backend.py test/runtime/test_deepseek_v4_config.py")
    r = subprocess.run([str(RUN), str(tree), long_set], capture_output=True, text=True, env=env, cwd=tree)
    assert r.returncode == 0, r.stdout + r.stderr
    logs = sorted((tmp_path / "logs").iterdir())
    assert len(logs) == 2, logs
    assert all(len(p.name) <= 200 + len(".log") for p in logs)


# TokenSpeed's ServerArgs memory query (python/tokenspeed/runtime/utils/common.py) and its from-import, and a test
# that, like test_deepseek_v4_config.py's ServerArgs cases and test_cuda_stream.py's staged-branch cases, asks the
# device for its memory and whether a graph capture is underway
TS_COMMON = """
import torch
def get_amdgpu_memory_capacity():
    if not torch.cuda.is_available():
        raise RuntimeError("No AMD GPU available. Ensure ROCm drivers and a ROCm-enabled PyTorch build are installed.")
    return min(torch.cuda.get_device_properties(i).total_memory // (1024 * 1024) for i in range(torch.cuda.device_count()))
"""
TS_SERVER_ARGS = "from tokenspeed.runtime.utils.common import get_amdgpu_memory_capacity\n"
DEVICE_QUERIES_TEST = """
import os, torch
from tokenspeed.runtime.utils import server_args
def test_server_args_memory_is_the_stand_ins():
    assert not torch.cuda.is_available()
    assert server_args.get_amdgpu_memory_capacity() == int(os.environ.get("WANT_MIB", 288 * 1024))
def test_no_capture_is_underway_without_a_device():
    assert torch.cuda.is_current_stream_capturing() is False
"""


def test_the_stand_in_answers_serverargs_memory_and_stream_capture_without_a_device(tmp_path):
    tree = fake_tree(tmp_path / "tree", packages=True)
    for rel, text in {"python/tokenspeed/__init__.py": "", "python/tokenspeed/runtime/__init__.py": "",
                      "python/tokenspeed/runtime/utils/__init__.py": "",
                      "python/tokenspeed/runtime/utils/common.py": TS_COMMON,
                      "python/tokenspeed/runtime/utils/server_args.py": TS_SERVER_ARGS,
                      "test/runtime/test_device_queries.py": DEVICE_QUERIES_TEST}.items():
        (tree / rel).parent.mkdir(parents=True, exist_ok=True)
        (tree / rel).write_text(text)
    env = dict(os.environ, NO_GPU_CACHE=str(tmp_path / "cache"), CPU_TESTS_ONLY="test/runtime/test_device_queries.py")
    r = subprocess.run([str(RUN), str(tree), "OFF"], capture_output=True, text=True, env=env, cwd=tree)
    assert r.returncode == 0 and "2 passed" in r.stdout, r.stdout + r.stderr
    env.update(CPU_TESTS_GPU_MEMORY_MIB="4096", WANT_MIB="4096")
    r = subprocess.run([str(RUN), str(tree), "OFF"], capture_output=True, text=True, env=env, cwd=tree)
    assert r.returncode == 0 and "2 passed" in r.stdout, r.stdout + r.stderr
    # without the stand-in (no marker, no plugin; still under no-gpu-run) the memory query raises as with no device
    no_gpu = RUN.parent.parent.parent / "board" / "no-gpu" / "no-gpu-run"
    out = subprocess.run([str(no_gpu), "--", "python3", "-c", "from tokenspeed.runtime.utils import server_args as s\n"
                          "s.get_amdgpu_memory_capacity()"], capture_output=True, text=True,
                         env=dict(python_env(tree / "python"), NO_GPU_CACHE=str(tmp_path / "cache")))
    assert out.returncode != 0 and "No AMD GPU available" in out.stderr, out.stdout + out.stderr


def test_a_default_set_file_the_tree_lacks_is_skipped_and_named(tmp_path):
    tree = fake_tree(tmp_path / "tree")
    (tree / "tokenspeed-kernel/test/amd/ops/moe/test_gluon_petit_variants.py").unlink()
    (tree / "test/runtime/test_deepseek_v4_config.py").unlink()
    env = dict(os.environ, NO_GPU_CACHE=str(tmp_path / "cache"))
    r = subprocess.run([str(RUN), str(tree), "OFF"], capture_output=True, text=True, env=env, cwd=tree)
    assert r.returncode == 0, r.stdout + r.stderr
    lines = r.stdout.strip().split("\n")
    assert lines[0].startswith("[OFF] kernel CPU set: (absent, skipped: test/amd/ops/moe/test_gluon_petit_variants.py) "
                               "3 passed"), lines
    assert "backend: 1 passed" in lines[0]
    assert lines[1] == "[OFF] test_deepseek_v4_config.py: (absent, skipped: test/runtime/test_deepseek_v4_config.py)"


def test_pythonpath_dirs_shadow_the_installed_package_and_a_missing_one_exits_2(tmp_path):
    """CPU_TESTS_PYTHONPATH puts a workspace-built package (here a fake tokenspeed_scheduler) ahead of the tree's and
    the system's, relative entries made absolute; a directory that does not exist exits 2 before any pytest."""
    tree = fake_tree(tmp_path / "tree")
    built = tmp_path / "built" / "tokenspeed_scheduler"
    built.mkdir(parents=True)
    (built / "__init__.py").write_text("BUILT_HERE = True\n")
    (tree / "test/runtime/test_scheduler_build.py").write_text(
        "import tokenspeed_scheduler\n\n\ndef test_built():\n    assert tokenspeed_scheduler.BUILT_HERE\n")
    env = dict(os.environ, NO_GPU_CACHE=str(tmp_path / "cache"), CPU_TESTS_ONLY="test/runtime/test_scheduler_build.py",
               CPU_TESTS_PYTHONPATH="built")
    r = subprocess.run([str(RUN), str(tree), "OFF"], capture_output=True, text=True, env=env, cwd=tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.startswith("[OFF] test/runtime/test_scheduler_build.py: 1 passed"), r.stdout
    env["CPU_TESTS_PYTHONPATH"] = f"built:{tmp_path / 'missing'}"
    r = subprocess.run([str(RUN), str(tree), "OFF"], capture_output=True, text=True, env=env, cwd=tmp_path)
    assert r.returncode == 2 and r.stdout == "", r.stdout + r.stderr
    assert "CPU_TESTS_PYTHONPATH" in r.stderr and "missing is not a directory" in r.stderr


FAKE_CARGO = """#!/bin/bash
# a cargo that reports where and how it ran, as two test binaries
echo "cwd=$(pwd) args=$* standin=${CPU_TESTS_PLATFORM_STANDIN:-} pythonpath=$PYTHONPATH" >&2
echo "   Compiling noise v0.1.0"
echo "     Running unittests src/lib.rs (target/debug/deps/a)"
echo "test result: ok. 3 passed; 0 failed; 1 ignored; 0 measured; 0 filtered out; finished in 0.01s"
echo "     Running tests/b.rs (target/debug/deps/b)"
if [ "${FAIL_ME:-}" = 1 ]; then
  echo "test b::one ... FAILED"
  echo "test result: FAILED. 1 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s"
  exit 101
fi
echo "test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s"
"""


def test_cargo_runs_cargo_test_from_the_engine_per_set_and_totals_the_binaries(tmp_path):
    """CPU_TESTS_CARGO runs `cargo test ARGS` from TREE/tokenspeed-engine under the stand-in and CPU_TESTS_PYTHONPATH,
    keeps the Running / test result / FAILED lines and totals them per set; a tree without the engine exits 2."""
    tree = fake_tree(tmp_path / "tree")
    (tree / "tokenspeed-engine").mkdir()
    (tree / "tokenspeed-engine/Cargo.toml").write_text("[workspace]\n")
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin/cargo").write_text(FAKE_CARGO)
    (tmp_path / "bin/cargo").chmod(0o755)
    (tmp_path / "built").mkdir()
    env = dict(os.environ, NO_GPU_CACHE=str(tmp_path / "cache"), PATH=f"{tmp_path / 'bin'}:{os.environ['PATH']}",
               CPU_TESTS_CARGO="--locked -p tokenspeed-host", CPU_TESTS_PYTHONPATH=str(tmp_path / "built"),
               CPU_TESTS_LOG=str(tmp_path / "logs"))
    r = subprocess.run([str(RUN), str(tree), "OFF", "FAIL_ME=1"], capture_output=True, text=True, env=env)
    assert r.returncode == 1, r.stdout + r.stderr
    lines = r.stdout.strip().split("\n")
    assert "Compiling" not in r.stdout
    assert lines[:5] == ["Running unittests src/lib.rs (target/debug/deps/a)",
                         "test result: ok. 3 passed; 0 failed; 1 ignored; 0 measured; 0 filtered out; finished in 0.01s",
                         "     Running tests/b.rs (target/debug/deps/b)",
                         "test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s",
                         "[OFF] cargo test --locked -p tokenspeed-host: 5 passed, 0 failed, 1 ignored in 2 test binaries: "
                         "exit 0"]
    assert "test b::one ... FAILED" in lines
    assert lines[-1] == ("[FAIL_ME=1] cargo test --locked -p tokenspeed-host: 4 passed, 1 failed, 1 ignored in 2 test "
                         "binaries: exit 101")
    logs = sorted((tmp_path / "logs").glob("*cargo_test*.log"))
    assert len(logs) == 2 and "Compiling noise" in logs[0].read_text()
    for log in logs:  # the whole output, cargo's stderr included
        (line,) = [x for x in log.read_text().split("\n") if x.startswith("cwd=")]
        fields = dict(f.split("=", 1) for f in line.replace("args=", "\0args=").replace(" standin=", "\0standin=")
                      .replace(" pythonpath=", "\0pythonpath=").split("\0"))
        assert Path(fields["cwd"].strip()).resolve() == (tree / "tokenspeed-engine").resolve()
        assert fields["args"].strip() == "test --locked -p tokenspeed-host" and fields["standin"] == "1"
        assert [Path(p).resolve() for p in fields["pythonpath"].split(":")[:3]] == [
            RUN.parent.resolve(), (tmp_path / "built").resolve(), (tree / "tokenspeed-kernel/python").resolve()]
    (tree / "tokenspeed-engine/Cargo.toml").unlink()
    r = subprocess.run([str(RUN), str(tree), "OFF"], capture_output=True, text=True, env=env)
    assert r.returncode == 2 and "no tokenspeed-engine/Cargo.toml" in r.stderr, r.stdout + r.stderr


FAKE_CMAKE = """#!/bin/bash
# a cmake that records its calls and, for --build, writes a gtest-like tokenspeed_scheduler_tests into the build dir
echo "cmake $* spdlog=$(python3 -c 'import tokenspeed_spdlog; print(tokenspeed_spdlog.WHERE)')" >> "$CMAKE_CALLS"
[ "${CMAKE_FAIL:-}" = 1 ] && { echo "CMake Error: no compiler"; exit 1; }
if [ "$1" = --build ]; then
  cat > "$2/tokenspeed_scheduler_tests" <<'EOF'
#!/bin/bash
echo "args=$* cwd=$(pwd) standin=${CPU_TESTS_PLATFORM_STANDIN:-}"
echo "[==========] Running 3 tests from 2 test suites."
echo "[       OK ] A.one (0 ms)"
if [ "${FAIL_ME:-}" = 1 ]; then
  echo "[  FAILED  ] B.two (1 ms)"
  echo "[==========] 3 tests from 2 test suites ran. (5 ms total)"
  echo "[  PASSED  ] 1 test."
  echo "[  SKIPPED ] 1 test, listed below:"
  echo "[  SKIPPED ] A.skip"
  echo "[  FAILED  ] 1 test, listed below:"
  echo "[  FAILED  ] B.two"
  exit 1
fi
echo "[==========] 3 tests from 2 test suites ran. (5 ms total)"
echo "[  PASSED  ] 2 tests."
echo "[  SKIPPED ] 1 test, listed below:"
echo "[  SKIPPED ] A.skip"
EOF
  chmod +x "$2/tokenspeed_scheduler_tests"
fi
"""


def test_cpp_builds_the_scheduler_tests_once_and_runs_them_per_set(tmp_path):
    """CPU_TESTS_CPP configures TREE/tokenspeed-scheduler into BUILD (tests on, Python bindings off, spdlog from
    CPU_TESTS_PYTHONPATH), builds tokenspeed_scheduler_tests, runs it per switch set from BUILD with the gtest
    arguments and totals gtest's summary; a failed build exits 1 with its tail, a tree without the scheduler exits 2."""
    tree = fake_tree(tmp_path / "tree")
    (tree / "tokenspeed-scheduler").mkdir()
    (tree / "tokenspeed-scheduler/CMakeLists.txt").write_text("project(x)\n")
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin/cmake").write_text(FAKE_CMAKE)
    (tmp_path / "bin/cmake").chmod(0o755)
    (tmp_path / "deps/tokenspeed_spdlog").mkdir(parents=True)
    (tmp_path / "deps/tokenspeed_spdlog/__init__.py").write_text("WHERE = 'pinned'\n")
    calls = tmp_path / "calls.txt"
    env = dict(os.environ, NO_GPU_CACHE=str(tmp_path / "cache"), PATH=f"{tmp_path / 'bin'}:{os.environ['PATH']}",
               CMAKE_CALLS=str(calls), CPU_TESTS_PYTHONPATH=str(tmp_path / "deps"), CPU_TESTS_LOG=str(tmp_path / "logs"),
               CPU_TESTS_CPP="build --gtest_brief=1", CPU_TESTS_JOBS="2")
    r = subprocess.run([str(RUN), str(tree), "OFF", "FAIL_ME=1"], capture_output=True, text=True, env=env,
                       cwd=tmp_path)
    assert r.returncode == 1, r.stdout + r.stderr
    build = (tmp_path / "build").resolve()
    c = calls.read_text().split("\n")
    assert c[0] == (f"cmake -S {tree.resolve()}/tokenspeed-scheduler -B {build} -G Ninja -DCMAKE_BUILD_TYPE=Release "
                    "-DTOKENSPEED_SCHEDULER_BUILD_TESTS=ON -DTOKENSPEED_SCHEDULER_BUILD_PYTHON=OFF "
                    f"-DFETCHCONTENT_BASE_DIR={build}/_deps spdlog=pinned")
    assert c[1] == f"cmake --build {build} --target tokenspeed_scheduler_tests -j 2 spdlog=pinned" and c[2] == ""
    lines = r.stdout.strip().split("\n")
    assert lines[:4] == ["[==========] 3 tests from 2 test suites ran. (5 ms total)", "[  PASSED  ] 2 tests.",
                         "[  SKIPPED ] 1 test, listed below:", "[  SKIPPED ] A.skip"]
    assert lines[4] == "[OFF] tokenspeed_scheduler_tests --gtest_brief=1: 2 passed, 0 failed, 1 skipped of 3: exit 0"
    assert "[  FAILED  ] 1 test, listed below:" in lines and "[  FAILED  ] B.two" in lines
    assert lines[-1] == ("[FAIL_ME=1] tokenspeed_scheduler_tests --gtest_brief=1: 1 passed, 1 failed, 1 skipped of 3: "
                         "exit 1")
    run_log = (tmp_path / "logs/OFF_cpp_--gtest_brief=1.log").read_text()
    assert f"args=--gtest_brief=1 cwd={build} standin=1" in run_log
    assert "cmake --build" not in run_log and (tmp_path / "logs/cpp_build.log").exists()
    env["CMAKE_FAIL"] = "1"
    r = subprocess.run([str(RUN), str(tree), "OFF"], capture_output=True, text=True, env=env, cwd=tmp_path)
    assert r.returncode == 1 and "CMake Error: no compiler" in r.stdout, r.stdout + r.stderr
    assert r.stdout.strip().endswith("failed (exit 1)") and "tokenspeed_scheduler_tests:" not in r.stdout
    (tree / "tokenspeed-scheduler/CMakeLists.txt").unlink()
    r = subprocess.run([str(RUN), str(tree), "OFF"], capture_output=True, text=True, env=env, cwd=tmp_path)
    assert r.returncode == 2 and "no tokenspeed-scheduler/CMakeLists.txt" in r.stderr, r.stdout + r.stderr
