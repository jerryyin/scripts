# tokenspeed/cpu-tests/ — TokenSpeed's tests without a GPU

`run_cpu_tests.sh TREE SWITCH_SET [SWITCH_SET...]` runs TokenSpeed's Gluon Petit owner tests that need no
device on one source tree (a checkout or a `git archive` export with patches applied), once per
switch set, while other users hold the GPUs:

- each pytest runs under `board/no-gpu/no-gpu-run` (every `/dev/kfd` and `/dev/dri/*` open refused
  and logged), with `PYTHONPATH` pointing at the tree's `tokenspeed-kernel/python`,
  `tokenspeed-kernel-amd/python` and `python`;
- a gfx950 stand-in (`cpu_standin.py`) replaces the two device probes a TokenSpeed import makes:
  `tokenspeed_kernel`'s platform becomes the owner fixture `mi350_platform` of
  `tokenspeed-kernel/test/conftest.py` (evaluated from that file), and Triton's active driver becomes
  a stub that answers the target queries (backend `hip`, arch `gfx950`, wave 64, device 0, stream 0)
  instead of probing the HIP runtime, which with no device finds `0 active drivers`. Both are static
  answers: nothing opens a device, and anything that needs one (loading a binary, a launcher, device
  properties) raises an `AttributeError` that says so. Each is applied right after its module
  (`tokenspeed_kernel.platform`, `tokenspeed_triton.runtime.driver`) executes. The pytest process
  installs it through `mi350_platform_plugin.py` (`-p mi350_platform_plugin`), and every Python
  child process (spawned servers, schedulers, workers) through `sitecustomize.py`: this directory
  is first on the inherited `PYTHONPATH`, and the runner exports `CPU_TESTS_PLATFORM_STANDIN=1`.
  Without that marker `sitecustomize.py` installs nothing. With or without it, it then runs the
  `sitecustomize` it shadows (the next one on `sys.path`);
- a switch set is one argument of space-separated `VAR=VALUE` pairs (`OFF` = none), at least one
  set; `run_cpu_tests.sh TREE OFF` is the minimal run;
- the stand-in also answers two device queries with no device, each falling through to the real query when
  a device is visible: TokenSpeed's `ServerArgs` memory resolution
  (`tokenspeed.runtime.utils.common.get_amdgpu_memory_capacity`, which raises `No AMD GPU available`) gets
  MI355X's 288 GiB (294,912 MiB; `CPU_TESTS_GPU_MEMORY_MIB` overrides it; `ServerArgs` only compares it with
  25,000 MiB), and `torch.cuda.is_current_stream_capturing` (which ROCm torch makes raise `hipErrorNoDevice`)
  answers `False`, as no capture can be underway without a device. So `test_deepseek_v4_config.py`'s
  `ServerArgs` cases and `test_cuda_stream.py`'s staged-branch cases run here instead of failing;
- per set: `tokenspeed-kernel/test/amd/ops/moe/test_gluon_petit.py` and
  `test_gluon_petit_variants.py` (extra arguments in `CPU_TESTS_KERNEL_ARGS`), then
  `test/runtime/test_gluon_petit_backend.py`; once, switches off,
  `test/runtime/test_deepseek_v4_config.py`. One summary line each; exit 1 if any failed. A file of this
  default set that `TREE` lacks (an older or other tree) is skipped and named on its line,
  `(absent, skipped: FILE)`, instead of failing the pytest.

```bash
tokenspeed/cpu-tests/run_cpu_tests.sh "$TREE" OFF "TOKENSPEED_PETIT_TRACE=1"
```

`CPU_TESTS_ONLY="PATH[::NODE] ..."` runs only the named tests instead of the sets above, under the
same `no-gpu-run` and platform plugin, each once per switch set given (pass `OFF` alone for a file
the switches do not affect). Paths are relative to `TREE`, separated by whitespace (spaces, tabs or
newlines: a list written one path a line works) and never globbed, so a node ID keeps its `[param]`; a word starting with `-` is a pytest option given to
every pytest (one word: `-x`, `--maxfail=1`, `-kname`; an option with a value is written `OPT=VALUE`).
`CPU_TESTS_SELECT="EXPR"` passes `-k "EXPR"` to every pytest, spaces included (`'e4m3 or prefill_fp8'`). Paths under `tokenspeed-kernel/` run in one
pytest from `tokenspeed-kernel` (as the kernel set does), the others in one from `TREE`: TokenSpeed's
two test trees are both packages named `test` and cannot share one pytest. One line per set and
directory (`(exit N)` appended when pytest fails); with `CPU_TESTS_PER_FILE=1`, one pytest and one line per
set and named path, for per-file counts from one invocation; exit 1 if any failed, 2 before running anything
when a named file is not in `TREE`. A pytest whose files all skip themselves at module level (status 5, "no tests
ran", e.g. TokenSpeed `2e1079b7`'s `test_gluon_petit_live_rows.py` without a CDNA4 GPU) is not a failure: its line
ends `(no tests ran)` instead of `(exit 5)`; status 5 with every test deselected or none collected still fails. With `--collect-only` among the options, the line instead lists
each collected node ID on its own line, then pytest's count; give no extra `-q` (the runner already
passes one, and a second makes pytest print per-file counts instead of IDs). The stand-in covers the platform and Triton target probes in
child processes too, and nothing else about the device. A test that needs more still fails here and
runs as a GPU job (`tokenspeed/tests-job.sh`) instead (the two device queries above are answered; anything
else, such as device properties or a launch, still fails). So a run can still report failures that come
from a missing device rather than from the change being tested. Read the failing case's error before
taking it as a regression. The gfx950 GPU test files (`tokenspeed-kernel/test/amd/gfx950/**`) are collected and fail
here: their module-level `if not is_cdna4(): pytest.skip(...)` does not skip, since the stand-in answers gfx950, and
their cases launch on the device; name no whole file of them in `CPU_TESTS_ONLY` and run them as a GPU job. A node
of one that only compiles or evaluates Python (`*_compiles_without_spills`, route-rule tests) runs here when named as
`PATH::NODE`.

```bash
CPU_TESTS_ONLY="tokenspeed-kernel/test/amd/ops/moe/test_gluon_petit.py" tokenspeed/cpu-tests/run_cpu_tests.sh "$TREE" OFF
```

`CPU_TESTS_LOG=DIR` (with any run) also writes each pytest's whole output, tracebacks included, to
`DIR/<set, directory and arguments>.log`, since the printed line keeps only the counts and failing node IDs.

`CPU_TESTS_PYTHONPATH=DIR[:DIR...]` (with any run) puts those directories on `PYTHONPATH` after this directory and
before the tree's, so a compiled package built from `TREE` outside the system Python shadows the installed one: a
scheduler change is tested against its own extension (`pip install --no-deps --target DIR ./tokenspeed-scheduler`,
then `CPU_TESTS_PYTHONPATH=DIR`) without reinstalling. Relative entries are made absolute; a missing directory exits
2 before anything runs.

`CPU_TESTS_CARGO="ARG..."` instead runs `cargo test ARG...` from `TREE/tokenspeed-engine` once per switch set, under the
same `no-gpu-run`, stand-in and `PYTHONPATH` (the engine's `ts-host` and `ts-scheduler` tests embed Python and import
`tokenspeed_scheduler` and `tokenspeed.runtime`), printing each test binary's `Running` and `test result` lines and its
failing tests, then `[SET] cargo test ARG...: P passed, F failed, I ignored in B test binaries: exit N`. Point
`CARGO_HOME`, `RUSTUP_HOME` and `CARGO_TARGET_DIR` at a write root first, one target directory per tree (cargo judges
freshness by file times, so a second tree built into the same target can reuse the first tree's build script outputs),
and raise `CPU_TESTS_TIMEOUT`, which covers the build too:

```bash
CPU_TESTS_TIMEOUT=7200 CPU_TESTS_PYTHONPATH=$SCHED CPU_TESTS_CARGO="--locked -p tokenspeed-control -p tokenspeed-host" \
  tokenspeed/cpu-tests/run_cpu_tests.sh "$TREE" OFF
```

`CPU_TESTS_CPP="BUILD [GTEST_ARG...]"` instead builds and runs the scheduler's C++ tests: it configures
`TREE/tokenspeed-scheduler` into `BUILD` (CMake with Ninja, `Release`, `TOKENSPEED_SCHEDULER_BUILD_TESTS=ON`,
`TOKENSPEED_SCHEDULER_BUILD_PYTHON=OFF`, FetchContent under `BUILD/_deps`), builds `tokenspeed_scheduler_tests` with
`CPU_TESTS_JOBS` jobs (4), and runs it from `BUILD` once per switch set under `no-gpu-run` with the given gtest
arguments, printing gtest's summary lines (`[==========]`, `[  PASSED  ]`, `[  SKIPPED ]`, `[  FAILED  ]`) and then
`[SET] tokenspeed_scheduler_tests ARG...: P passed, F failed, S skipped of N: exit N`. CMake takes `tokenspeed-spdlog`
from `PYTHONPATH`, so `CPU_TESTS_PYTHONPATH=DIR` pins the tree's version (`pip install --no-deps --target DIR
tokenspeed-spdlog==<the tree's pin in tokenspeed-scheduler/pyproject.toml>`) when the system Python holds another;
`nanobind` comes from the system Python. A failed configure or build prints its last 20 lines and exits 1;
`CPU_TESTS_LOG` keeps the build's output (`cpp_build.log`) and each run's. One `BUILD` per tree; a second run with the
same tree finds the build up to date. Base against head, with a test file added to the base:

```bash
CPU_TESTS_PYTHONPATH=$DEPS CPU_TESTS_CPP="$WS/build/cpp-base --gtest_brief=1" tokenspeed/cpu-tests/run_cpu_tests.sh "$BASE" OFF
CPU_TESTS_PYTHONPATH=$DEPS CPU_TESTS_CPP="$WS/build/cpp-head --gtest_filter=LongPrefillCap*" \
  tokenspeed/cpu-tests/run_cpu_tests.sh "$HEAD" OFF "TS_CAP_OFF_PRINT=1"
```

`CPU_TESTS_SCRIPT="PATH [ARG...]"` instead runs one test file as a plain script (`python3 PATH ARG...`, e.g.
`test_deepseek_v41_attn_compile.py --mono-isa DIR`, `--moe-registers`, `--moe-plan`) once per switch set, from
the file's directory, under the same `no-gpu-run` and stand-in, its output passed through and a last line
`[SET] PATH ARG...: exit N`; a relative argument naming an existing path is made absolute first.

`CPU_TESTS_MODULE="MODULE [ARG...]"` instead runs a package's command-line mode, `python3 -m MODULE ARG...`, once per
switch set from `TREE` (the module found on the tree's Python directories, or `CPU_TESTS_PYTHONPATH`'s), under the same
`no-gpu-run` and stand-in, its output passed through and a last line `[SET] -m MODULE ARG...: exit N`; a relative
argument naming an existing path is made absolute first. E.g. a region table's boundary probes as JSON lines,
`CPU_TESTS_MODULE="tokenspeed_kernel.regions tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.dep8_regions:DEP8_MXFP8_REGIONS --probes"`
(a module run as a file cannot be: `tokenspeed_kernel/platform.py` shadows the standard `platform` module there;
test `test_module_runs_python_m_per_set_from_the_tree`).

`CPU_TESTS_ASM_DIR=DIR` (with any run) makes the platform plugin also write the AMDGCN of every
`tokenspeed_triton.compile` call a test makes (a compile test's own builds, Triton cache hits included), and of
every compile a JITFunction makes when launched or warmed up (`JITFunction.warmup`, as the Gluon compile tests
build: the plugin wraps `tokenspeed_triton.compiler.compile`, the name `jit.py` binds to each JITFunction, before
the first test, and the `compile` attribute of every JITFunction bound before it; a kernel already in a
JITFunction's in-memory cache is not built again and writes none; test
`test_asm_dir_writes_the_listing_of_a_gluon_warmup_compile`), to
`DIR/<node id>.<n>.<kernel>.s` (the node id with every character outside `[A-Za-z0-9_.=-]` replaced by `_`,
`n` the build's index within the test from 0), so a consolidation can show that every compile case of
TokenSpeed's `_compile` test files builds the same instructions on two trees: run the same files on both
with a directory each, then `compile_check.py compare-dirs` the two directories (every same-named pair
compared, a name on one side only reported; one `compared N, identical M, ...` line, exit 1 on any difference). With more than one
switch set, each set's listings go to `DIR/<set>` (the set with every character outside `[A-Za-z0-9_.=-]`
replaced by `_`: `DIR/OFF`, `DIR/TOKENSPEED_X=1`), so one run covers several sets without one set's listing
overwriting another's.

```bash
CPU_TESTS_ASM_DIR=asm-old CPU_TESTS_ONLY="$COMPILE_TESTS" tokenspeed/cpu-tests/run_cpu_tests.sh "$OLD_TREE" OFF
CPU_TESTS_ASM_DIR=asm-new CPU_TESTS_ONLY="$COMPILE_TESTS" tokenspeed/cpu-tests/run_cpu_tests.sh "$NEW_TREE" OFF
python3 tokenspeed/cpu-tests/compile_check.py compare-dirs asm-old asm-new
```

`test_run_cpu_tests.py` runs it on a fake tree (platform taken from the fixture, device open
refused, a failing set fails the run; `CPU_TESTS_ONLY` with both packages, a bracketed node ID,
`--collect-only`, `CPU_TESTS_PER_FILE=1` and a missing file; a child process sees the platform and the stub Triton driver). It also checks that
`sitecustomize.py` needs the marker and still runs the one it shadows, that the stub driver
answers target queries only, and that `CPU_TESTS_ASM_DIR` writes each compile's listing under its test's
node id.

`compile_check.py compile --ts-src TREE --kernel KERNEL` compiles one TokenSpeed kernel for
gfx950 without a GPU (`cpu_standin.py`'s stub Triton driver answers the target queries, nothing is launched) and
prints compile time, VGPRs, LDS bytes and instruction count (`--asm-out` writes the AMDGCN). The
kernels are Gluon Petit's `stage1`, `stage2`, `combine` and its opt-in variants `stage1_n128`
(`TOKENSPEED_PETIT_STAGE1_N128`), `stage2_n128` (`TOKENSPEED_PETIT_STAGE2_N128`),
`stage1_fused` (stage two inside the stage-1 launch, `MegaMoEStage12`, `TOKENSPEED_PETIT_FUSED_STAGE2`) and
`stage1_fused_combine` (the combine inside it too, `MegaMoEStage12Combine`, `TOKENSPEED_PETIT_FUSED_COMBINE=1`)
where the tree has them, `combine_residual` (`TOKENSPEED_PETIT_FUSE_POST`) and `trace_ping` (`TOKENSPEED_PETIT_TRACE=1`), each for
the workspace `_megamoe_config` sizes at `--ep 4|8` (default 4) and per-rank capacity `--capacity N` (default
1024), and stage 1 (also its `stage1_*` variants) with the tile `--stage1-tile m32|m64w4|m64w8` (default `m32`; `Kernels`' 64-row tile with 4 or
8 warps) and, with `--pipelined-dispatch`, the dispatch of `TOKENSPEED_PETIT_PIPELINED_DISPATCH`
(`Kernels(pipelined_dispatch=True)`; a tree without it is refused, and the other kernels refuse the flag; tests
`test_pipelined_dispatch_applies_to_stage1_kernels_only`, `test_pipelined_dispatch_compiles_on_the_tree_given`), and
stage 1 and stage 2 (also their `stage1_*` / `stage2_*` variants), with `--compute-inter N`, computing only the first N
intermediate columns as `TOKENSPEED_PETIT_LOGICAL_INTER` does (`Kernels(compute_inter=N)`, N a multiple of 256 from 512;
a tree without it is refused, and the other kernels refuse the flag; tests
`test_compute_inter_applies_to_stage1_and_stage2_kernels_only`, `test_compute_inter_compiles_on_the_tree_given`), and
`stage1_fused_combine` with `--finish-combine`, the fused combine with vLLM's finish handoff of
`TOKENSPEED_PETIT_FUSED_COMBINE=2` (`Kernels(finish_combine=True)`), and `combine` and `stage1_fused_combine` with
`--zero-filler`, the combine zeroing a padded replay's filler rows as `TOKENSPEED_PETIT_COMBINE_ZERO_FILLER` does
(`Kernels(zero_filler=True)`; a tree without the keyword is refused, and the other kernels refuse the flags; tests
`test_finish_combine_and_zero_filler_apply_to_their_kernels_only`,
`test_finish_combine_and_zero_filler_compile_on_the_tree_given`), and `stage1_fused` and `stage1_fused_combine` at
`--stage1-tile m64w8` with `--share-w2`, the fused stage two's tickets of two blocks of one expert sharing W2 as
`TOKENSPEED_PETIT_STAGE2_SHARE_W2` does (`Kernels(share_w2=True)`; a tree without the keyword is refused, and the other
kernels and tiles refuse the flag; tests `test_share_w2_applies_to_fused_m64w8_kernels_only`,
`test_share_w2_compiles_on_the_tree_given`), and the stage 1 kernels with `--pipelined-dispatch --lists-ahead`, the
pipelined dispatch's producers pushing their lists back to back as `TOKENSPEED_PETIT_PUSH_LISTS_AHEAD` does
(`Kernels(lists_ahead=True)`; a tree without the keyword is refused, and the other kernels and a stage 1 without
`--pipelined-dispatch` refuse the flag; tests `test_lists_ahead_applies_to_pipelined_stage1_kernels_only`,
`test_lists_ahead_compiles_on_the_tree_given`), and `stage1_fused_combine --finish-combine` with
`--combine-reducers R`, the finish handoff's CTAs from R up leaving after their stage-two tickets and R CTAs waiting and
reducing as `TOKENSPEED_PETIT_COMBINE_REDUCERS` does (`Kernels(combine_reducers=R)`; a tree without the keyword is
refused, and the other kernels and a fused combine without `--finish-combine` refuse the flag; tests
`test_combine_reducers_applies_to_the_finish_handoff_only`, `test_combine_reducers_compiles_on_the_tree_given`),
and `stage1_fused` and `stage1_fused_combine` with
`--weight-policy`, each fused ticket's weight loads cached for an expert with several blocks and non-temporal for a
lone one as `TOKENSPEED_PETIT_WEIGHT_POLICY` does (`Kernels(weight_policy=True)`), and with `--share-w2
--stage2-quad`, an expert's full 128-row quads taking tall stage-two tickets of four blocks by one W2 tile as
`TOKENSPEED_PETIT_STAGE2_QUAD` does (`Kernels(share_w2_quad=True)`), and at `--stage1-tile m64w8` with `--share-w13`, an
expert's full 128-row pairs of stage-1 tiles taking tall tickets that load each W13 K stage once for both as
`TOKENSPEED_PETIT_STAGE1_SHARE_W13` does (`Kernels(share_w13=True)`; a tree whose `Kernels` lacks the keyword is refused
with the reason, so `--stage2-quad` and `--share-w13` compile only on a tree that has them; the other
kernels refuse `--weight-policy`, `--stage2-quad` needs `--share-w2` and `--share-w13` the fused kernels at m64w8; tests
`test_weight_policy_and_stage2_quad_apply_to_their_kernels_only`,
`test_weight_policy_and_stage2_quad_compile_on_the_tree_given`), each
printed with the result, and, not Petit, `a4w4_ep_finalize`, the A4W4 EP registration's one-launch finalize
(`TOKENSPEED_A4W4_EP_FUSED_FINALIZE`), and, not MoE, `mxfp8_decode`, the gfx950 MXFP8 decode GEMM
(`gemm/mxfp8/decode.py`) at `--mnk M,N,K`, launched through its own `_launch` with the config
`_choose_config` picks or `--config` (8 ints: BLOCK_M, BLOCK_N, BLOCK_K, WARPS_M, WARPS_N, NUM_BUFFERS,
SPLIT_K, NUM_XCDS; `main`'s `_launch`, below); only its JIT launch becomes `warmup()` and its split-K scratch and
counter check
CPU stand-ins, and it also prints the config, grid, SGPRs, VGPR/SGPR spills and scratch bytes (on a tree whose
`_choose_config` takes `fp32_scales`, the UE8M0 config). `mxfp8_large` is the gfx950 UE8M0 MXFP8 large-tile GEMM
(`gemm/mxfp8/mm.py`, `gluon_mm_mxfp8_gfx950`) at `--mnk M,N,K` as `launch_gluon_mm_mxfp8_gfx950` launches it (E4M3
operands, row-major scales, BF16 out: async scale copies wherever K is a multiple of 256), with the tile and split
`_native_launch_config` picks or `--config BLOCK_M,BLOCK_N,SPLITS` (3 ints, installed for row M only as a one-row
`_NATIVE_TUNED_CONFIGS` override, as the kernel benchmark's `large_tile_config` does, and read at any row: a tree
whose `_native_launch_config` reads that table only where `dep8_regions.uses_tables(N, K, M)` holds gets
`uses_tables` forced for the launch's N, K and M during the call, restored after, the launch options staying the
row's own; a compile whose `BLOCK_M`, `BLOCK_N` and `SPLITS` still differ from `--config` exits 2 naming both; test
`test_mxfp8_large_config_is_the_compiled_tile_at_any_row`); its JIT launches become
`warmup()`, its device check sees CPU tensors as device tensors and its split-K scratch is a CPU stand-in (the
reduce is compiled, not reported). It prints the config, waves (`WARPS_M x WARPS_N`), scale mode, grid, whether a
reduce follows, the MFMA instruction and count and the resources `dsv41_selected` prints; a tile the tree cannot
compile exits 1 after the compiler's message (e.g. a 128-column UE8M0 tile before TokenSpeed could compile it:
`SplitOp requires at least 2 elements per thread`). `--fp32-scales` compiles the FP32 block-scale contract
instead (block size [128, 128], `_fp32_launch_config`'s tile, no `--config`). `mxfp8_grouped` is the grouped
MXFP8 GEMM of DeepSeek V4.1's wo_a (`gemm/mxfp8/grouped.py`, `TOKENSPEED_DSV41_WO_A_FP8`) at `--mnk M,N,K` (N and K a
group, `--groups G`, default 8) as `_launch_grouped` launches it: up to 1,024 rows the decode kernel with `GROUP_N`
(`grouped_decode_config`'s tile, or `--config`, `mxfp8_decode`'s 8 ints), with `--quant-out` its group-32 E4M3
epilogue (`QUANT_OUT`); above, `mxfp8_large`'s kernel with `GROUP_N` (the separate quantize after it is not compiled);
a tree without `grouped.py` but with `main`'s grouped quantizing decode GEMM (#4815,
`decode.py`'s `launch_gluon_grouped_mm_mxfp8_decode_quant_gfx950`: the stacked weight always preshuffled, the output
always quantized) compiles that launch instead, with `--quant-out` (refused without it), at the config its
`_choose_grouped_quant_config` picks for the row (or `--config`; a row its table does not key is refused) and prints
`path=decode_quant`; a tree with neither is refused with the reason (test
`test_grouped_takes_mains_grouped_quant_gemm_without_grouped_py`, and with `COMPILE_CHECK_TS_SRC` the two-group
compile in `test_grouped_mxfp8_compiles_on_the_tree_given`). It prints `path=decode|large_tile|decode_quant`, the
config, grid and `mxfp8_large`'s resources. `--b-preshuffled` (those three) launches them on a (16, 16)-preshuffled weight
(`b_preshuffled=True`, TokenSpeed's `gemm/mxfp8/preshuffle.py`), refused on a tree whose launchers lack it;
`TOKENSPEED_MXFP8_PRESHUFFLE_DIRECT_B=0` in the environment keeps the decode kernel's B in LDS. Without `--config`,
`mxfp8_decode --b-preshuffled` compiles the config the tree's `_choose_config` picks for a preshuffled weight (its
`b_preshuffled` argument, where the tree has it; else the row-major weight's). On a TokenSpeed main tree (its `decode._launch` takes `swiglu` and `B_preshuffled` positionally, #4578 and
#4688) `mxfp8_decode` launches the plain kernel and, with `--b-preshuffled`, main's preshuffled weight with its own
config (`_choose_preshuffled_config`, B_preshuffled the weight's own tensor; a row without one is refused, give
`--config`; test `test_mxfp8_decode_compiles_mains_launch`); the line adds `lds_scales` and `scale_chunk` where the
launcher passes them. `mxfp8_large --shuffled-scales` passes the weight scales in main's #4563 shuffled
order as well (`shuffled_B_scales`, main's served call; the line adds `shuffled_scales`, the launch's
`SHUFFLED_B_SCALES`). Also not MoE,
`dsv41_selected` is the gfx950 DeepSeek V4.1 selected attention (`attention/dsv41/selected.py`) as
`launch_gluon_dsv41_selected_attention_gfx950` launches it at `--rows R` (default 768: a 128-request
decode graph x 6 rows) x `--heads H` (default 64), 128 SWA + 512 global slots a row and the 64-dim RoPE epilogue
(`--swa-only`: no global reader; `--no-rope`: plain); its JIT launches become `warmup()` and its CUDA-device
check sees CPU tensors as device tensors, and it prints the grid, VGPRs, AGPRs, SGPRs, spills, scratch, LDS,
occupancy and MFMA count. `--waves` compiles the opt-in eight-wave kernel instead (`selected_waves.py`,
`gluon_dsv41_selected_attention_waves_gfx950`, the launch with `waves=True`; a tree without it says so and exits),
and the printed `name=` says which kernel was compiled (the eight-wave one also when TokenSpeed's
`TOKENSPEED_DSV41_SELECTED_WAVES=1` selects it without `--waves`, the four-wave one when the launcher's plan
does not admit the shape). `--waves --persistent` compiles that kernel's persistent work-list mode
(`gluon_dsv41_selected_attention_persistent_gfx950`, the launch with `persistent=True` too, a 256-program grid) on a tree
whose `selected.py` has `use_selected_persistent` (an opt-in; a tree without it
says so and exits; `--persistent` alone is refused). `--waves --fp8` compiles the eight-wave kernel's FP8 operand
mode (the launch with `fp8=True`, on a tree whose `selected.py` has `use_selected_fp8`; `TOKENSPEED_DSV41_SELECTED_FP8=1`
selects it as well; refused with `--persistent`), and `--waves --query-rope` the launch with `query_cos_sin` (a
64-dim forward table: the kernel rotates the query's RoPE tail in its prologue, `TOKENSPEED_DSV41_FUSED_ATTN_ROPE`;
a tree whose launcher lacks it says so and exits; the line adds `fp8=True` / `query_rope=True`). A tree whose FP8 mode runs a work list
(`TOKENSPEED_DSV41_SELECTED_LIST=1`: a plan kernel, `gluon_dsv41_selected_attention_list_gfx950` and the tail
reduce) reports the list kernel, never the plan or the reduce; a tree whose FP8 mode has the row loop
(`TOKENSPEED_DSV41_SELECTED_FP8_LOOP=1` with the FP8 switch and `--waves`: `gluon_dsv41_selected_attention_loop_gfx950`,
`min(rows, 256)` programs) reports the loop kernel where the launch takes it. `--kv-e4m3` gives both caches 512-byte
E4M3 rows at unit scale (the `TOKENSPEED_DSV41_KV_E4M3=1` format) instead of the 528-byte SWA and 288-byte
global rows; a tree with that format (`selected.py`'s `_E4M3_ROW_BYTES`) reads them in the eight-wave kernel's FP8 mode
in place whatever `--waves` and `--fp8` say, a tree without it says so and exits; the line adds `kv=e4m3`. On a tree
whose launcher takes no `waves` keyword (the reworked FP8 attention, where the E4M3 rows alone choose the eight-wave
kernel) `--waves` passes nothing with `--kv-e4m3`, so `--kv-e4m3 --waves --query-rope` compiles the served decode
there, and `--waves` without `--kv-e4m3` is refused (test `test_dsv41_selected_waves_on_a_tree_that_chooses_by_the_rows`).
`--out-group32` (with `--waves` and `--fp8`, or `--waves --kv-e4m3` on a tree whose E4M3 rows choose the eight-wave
kernel; or `dsv41_dense_prefill --kv-fp8`) launches with `out_group32`, the FP8 wo_a's group-32 E4M3 codes and UE8M0
bytes written in the attention's epilogue (`TOKENSPEED_DSV41_WO_A_FP8`); on a launcher that takes main's
`out_scales` instead, `out` is the E4M3 codes in q's shape [rows, heads, 512] and `out_scales` the uint8 bytes
[rows, heads x 16]; a tree whose launcher takes neither says so and exits; the line adds `out_group32=True` (tests
`test_dsv41_out_group32_option`, `test_dsv41_selected_waves_on_a_tree_that_chooses_by_the_rows`).
`dsv41_dense_prefill` is the gfx950 DeepSeek V4.1 dense-workspace prefill attention
(`attention/dsv41/dense_prefill.py`; in a tree before upstream #4211, 072033cca, such as the campaign branches, the
same kernels under the legacy `attention/dsv4/prefill.py` and `sparse_prefill.py` names, `gluon_dsv4_prefill_*`) as
`launch_gluon_dsv41_dense_prefill_gfx950` (legacy: `launch_gluon_dsv4_prefill_gfx950`) launches it at `--rows R`
query tokens (default 2560) x `--heads H` (default 64) x `--width W` selected rows a token (default 640: 128 SWA +
512 top-k) over a `--kv-rows N`-row BF16 workspace (default 4096; 2,097,152 rows or more is 2 GiB, where a tree
with the 64-bit row gather compiles it); CPU tensors (zero pages, never touched) pass its device checks, and it
prints the kernel the launcher picked (`name=`: the 16-head-group `gluon_dsv41_dense_prefill_gfx950`, or for 64
or 128 heads above width 128 the sparse kernel's K64 tile up to 256 workgroups, else K32) with the same resources
as `dsv41_selected`. `--kv-fp8` makes the workspace E4M3, which a tree with `attention/dsv41/dense_prefill_fp8.py`
(the opt-in FP8-dot prefill) hands to
`gluon_dsv41_dense_prefill_fp8_kernel` (64 or 128 heads; the line adds `kv_dtype=fp8`), or on a tree with upstream
#5091's FP8 prefill to `gluon_dsv41_dense_prefill_fp8_gfx950` through its own launcher
`launch_gluon_dsv41_dense_prefill_fp8_gfx950` (`fp8_prefill_names`); a tree without it says so and exits. A launcher
that keeps a zero row in the scratch region (`tokenspeed_kernel_amd._scratch.device_constant`, `main` since #4986)
gets the factory's CPU tensor, in `dsv41_selected` and `dsv41_dense_prefill` alike, and `dsv41_selected` compiles the
eight-wave reduce where the launch takes it and leaves a separate query `rope_inplace` uncompiled (it returns its
input). Also not MoE, `dsv41_codec_<name>` compiles the DeepSeek V4.1 cache codec's Triton kernels as the portable ops
(`tokenspeed_kernel/ops/attention/dsv41/triton.py`) launch them on `main`'s served path, the codec's device check
bypassed, over CPU tensors of 444 rows: `q_norm_swa` (the decode's fused q-latent norm and SWA insert,
`_rmsnorm_fp8_group32_swa_insert`), `swa_rope_scatter` (the prefill's SWA insert, `_swa_rope_insert`), `pack_global` /
`pack_swa` (`cache_scatter`'s `_pack_kernel`), `gather_swa` / `gather_global` (`cache_gather` into BF16),
`gather_global_fp8` (into E4M3, the FP8 prefill workspace's history; a tree whose codec refuses it says so and exits)
and `gather_swa_f32` (into FP32); on CPU tensors `cache_gather` takes the byte-wise `_gather_kernel`. The line names
the compiled kernel (`name=`), its grid and resources (test `test_dsv41_attention_and_codec_compile_on_the_tree_given`). `--kv-fp8 --qo-rope` compiles that kernel as the fused-RoPE call launches it (positions and the 64-dim
query and output tables: the query rotated in the prologue, the output rotated back in the epilogue; a tree whose
`gluon_dsv41_dense_prefill_fp8_gfx950` lacks `rotate_output` says so and exits; the line adds `qo_rope=True`).
For the residual reader EXPERIMENT, `mhc_mega` at 468 rows and `mhc_shifted` at 32768 rows compile the first prepared gfx950 join launch via the real launcher with 256 compute units and available counters. Use `--consumer attention` for FP8 or `ffn` for BF16. Append `_reader` for the second local term or `_probe` for the additional diagnostic rounded store. Compare unsuffixed assembly against the starting tree with `compare-dirs`. This checks compilation, not device arithmetic or the finish launch.

Also not MoE, `mhc_post`, `mhc_mixes_project`, `mhc_mixes_reduce` and `mhc_apply_pre` are DeepSeek V4.1's served
four-kernel hc=4 mHC seam on gfx950 (`ops/gfx950/mhc.py`), `mhc_post_apply_pre` its post and apply-pre in one
launch (`launch_gluon_mhc_post_apply_pre_gfx950`, `TOKENSPEED_DSV41_MHC_POST_APPLY_PRE`) and `mhc_seam` its
one-launch seam (`launch_gluon_mhc_seam_gfx950`, `TOKENSPEED_DSV41_FUSED_MHC_SEAM`), and `mhc_fold`,
`mhc_input_norm`, `mhc_fold_streams` and `mhc_input_norm_reduce` the decode seam with the mixes folded in
(`launch_gluon_mhc_post_apply_pre_mixes_gfx950`, `TOKENSPEED_DSV41_MHC_FOLD_MIXES`: the folded launch of one warp a
16-row block, the layer input's norm, the folded launch of one warp a stream with `TOKENSPEED_MHC_FOLD_STREAMS=1`, the
norm and the mixes' reduce in one launch with `TOKENSPEED_MHC_FOLD_NORM_REDUCE=1`, and `mhc_split_weight` the mixes
weight's BF16 terms made once a weight for `TOKENSPEED_MHC_FOLD_WEIGHTS_AHEAD=3`, each form's module switch set
for its compile and restored, `MHC_FOLD_FORMS`; the fold is an opt-in TokenSpeed build on no branch, so a tree without
its launcher refuses all five, and one without a form's kernel or switch that form; a tree without the others, or
without `mhc.py`, is refused too), each as its launcher launches it at hidden 5120 and `--rows R` (default 450; `mhc_seam`
at most 1024) with `--consumer attention` (default: the layer input's group-32 E4M3 / UE8M0 codes) or `ffn` (BF16 only), printing the
grid and `mxfp8_large`'s resource fields (tests `test_mhc_options_apply_to_the_mhc_kernels_only`,
`test_a_kernel_is_refused_on_a_tree_without_its_file`, `test_mhc_fold_kernels_refuse_a_tree_without_them_and_restore_the_form_switch`,
`test_mhc_seam_kernels_compile_on_the_tree_given`).
`router_splitk_gemm` is the gfx950 split-K router gate GEMM (`ops/gfx950/moe/router_gemv.py`,
`launch_gluon_router_splitk_gemm_gfx950`; a tree without it is refused) at DeepSeek V4.1 Flash's gate (BF16 `[R, 5120]`
by `[384, 5120]`, FP32 k-slice partials) and `--rows R` (default 470), its row bucket's config or `--config
BLOCK_M,BLOCK_N,BLOCK_K,K_ITERS[,WAVES[,XCD_SLABS]]`, the line naming the config, k-slices, waves and workgroups; `sqrt_softplus_topk --splits S`
compiles the Triton top-k reading S such partials where the tree's kernel has `SPLITS` (else refused)
(`test_router_splitk_gemm_and_partials_topk_compile_on_the_tree_given`).
Also not MoE, `dsv41_index_select` is the gfx950 DeepSeek V4.1 indexer's row select (`attention/dsv41/indexer.py`) as
`launch_gluon_dsv41_index_topk_select_gfx950` launches it over FP32 logits `--rows R` (default 8192) x `--width W`
(default 12288) for `--index-topk K` picks (default 512), with live widths (a full layer's call; `--index-no-limits`:
none) and with `--index-candidates` candidate blocks (a consumer's call); `--index-path radix` or `two-pass` forces the
one-read radix select (`TOKENSPEED_DSV41_RADIX_SELECT=1`) or the two-pass select (`=0`) on a tree with the radix
select (a tree without it is refused), `auto` (default) takes the tree's route. On a tree whose radix select serves
only the two-level consumer select, by rule (`radix_select_kernel` takes `force`; no `TOKENSPEED_DSV41_RADIX_SELECT`,
no `_RADIX_MODE`: the reworked indexer), `radix` compiles `_launch_radix_select(..., force=True)` wherever the row's
keys fit (else the launcher's two-pass select, as `=1` did) and `two-pass` and `auto` the launcher's select, and no
attribute is left on the module (`RADIX_FORCE_RULE`, test
`test_dsv41_index_select_radix_path_on_a_forced_and_a_mode_tree`). It prints the kernel the launch
compiles (`name=`: `gluon_dsv41_index_topk_select_gfx950`, `gluon_dsv41_index_topk_radix_gfx950` or
`gluon_dsv41_index_topk_radix_lds_gfx950`), its grid and waves, `mxfp8_large`'s resource fields and `shared_bytes`
(the kernel's LDS, `metadata.shared`: Gluon allocates it dynamically, so the AMDHSA field reads 0).
`dsv41_index_qpack` is the indexer's query pack as an index call meets it: the folded RoPE and pack
(`attention/dsv41/_gluon/indexer.py` `rope_pack_index_q`, `_rope_pack_index_queries`) on a tree that has it, else
the scorer's own pack (`_pack_index_q`, `_pack_index_queries_padded`), over BF16 q `[--rows R, 32, 128]` (tests
`test_dsv41_index_options_apply_to_its_kernels_only`, `test_dsv41_index_defaults_reach_the_compile`,
`test_dsv41_index_kernels_compile_on_the_tree_given`).
TokenSpeed's switches in the environment apply as at a server's import. The Petit kernels need a TokenSpeed whose `tokenspeed_kernel.ops.moe.gluon` has
`_megamoe_config`: 46671ec2c and later on `users/jerryyin/ep4-beats-tp4` (with a `petit_kernel` first argument)
or upstream main from #4071 (a04b9012) on (without it); the tool takes either form, and says so and exits on a tree
with none. A tree whose `MegaMoEStage1` / `MegaMoECombine` take the `(live, padded)` row pair (`live_rows`, before
the `Kernel` constexpr) gets it passed; without it those compiles failed with `missing 1 required
positional argument: 'Kernel'`. From TokenSpeed #5023 on (1c3bf6495, in `main` from 5bee7b92: the jit takes
`SOLUTION_ID`) the per-stage kernels (`stage1*`, `stage2*`, `combine*`) take, after the runtime arguments, the named
constexprs `Invoke` passes (`SOLUTION_ID`, `SOURCES`, and each other upper-case argument from the `Kernels` argument of
that name in lower case: `EXTERNAL`, `M64`, `W8`, `REDUCE_ROUTES`, `SPLIT_HOT_EXPERTS`, `PIPELINED_DISPATCH`,
`COMPUTE_INTER`) and the stages' `llvm_fn_attrs=raw_lds_attrs(...)` (not the combine's), listed on the info line as
`constexprs=` and `lds=`; a `Kernels` parameter without a default that no switch sets (the decode modes'
`fuse_stage2`, `split_hot_experts`, `pipelined_dispatch`, `compute_inter`) is passed off, 0 for a count and else
`False` (`PETIT_NAMED_CONSTEXPR_RULE`; before it such trees failed with `missing ... 'SOURCES', 'EXTERNAL', 'M64',
and 'W8'` and `Kernels() missing ... 'fuse_stage2'`); an older tree's compiles are unchanged (tests
`test_petit_kernels_passes_required_modes_off_and_names_every_argument`,
`test_petit_named_constexprs_by_the_jits_argument_names`, `test_petit_stages_compile_on_the_tree_given`).
`petit_launch` compiles Petit's launches as the tree's
`MegaMoESolutionAdapter.Invoke(params, compile_only=True)` makes them (`MegaMoEStage1Early`, the prompt rows' early
stage two, among them where the tree has it) for one call of `--rows R` rows a rank (required;
`--ep`, `--capacity`, `--profile` as for the Petit kernels, and `--profile gpt_oss_120b`, the owner test's one profile
with biases, EP8 only; test `test_petit_launch_takes_the_biased_gpt_oss_profile_on_the_tree_given`; and `--profile dsv4`,
`kimi_k3` and `muse_spark`, the owner test's other EP8-only profiles; test
`test_petit_launch_takes_the_other_ep8_profiles_on_the_tree_given`): the call's own solution and tiles, the kernels the tree's
`TOKENSPEED_PETIT_*` switches in the environment choose, and every keyword Invoke passes to each warmup (`llvm_fn_attrs`
among them); `--input-bf16` passes BF16 rows with `input_bf16=True` (a tree whose `MegaMoEParams` lacks it is
refused). `stage1_tile` reports the first warmup's kernel and warp count. Fused prompt uses its 128-row
`PromptInput` tile even though its weight layout uses 64 rows. A separate 128-row stage one reports
`m128_w8`. Missing tile geometry or warp count gives `unknown`. The two-argument tile query assumes
packed inputs and can predict fusion for a BF16 call that actually launches three kernels.
The line names each launch with its `amdgpu-lds-size` request and its listing's
`.amdhsa_group_segment_fixed_size` (`launches=MegaMoEStage1:lds=65552:group_segment=65552,...`; `lds=-` for a
launch without the request): a stage launched without the request reserves no LDS (TokenSpeed #4809), and
`launch_compile_s=MegaMoEStage1:6.1,...` each launch's warmup seconds (a Triton cache hit compiles nothing). The listing
written to `--asm-out` is the first launch's; `--asm-dir DIR` writes every launch's listing as `DIR/<launch name>.s`
(a name launched again numbered from its second launch, `<name>-2.s`: `PETIT_LAUNCH_LISTING_RULE`), so `compare-dirs`
pairs two calls' launches by name (tests `test_petit_launch_needs_rows_and_takes_input_bf16_alone`,
`test_petit_launch_asm_dir_writes_every_launch`, `test_petit_launch_compiles_every_stage_with_its_lds`).
`--force-decode-mode MODE=ROWS` (repeatable, `petit_launch` only) forces a decode mode through the tree's
`kDecodeModesForced` hook instead of a `TOKENSPEED_PETIT_*` variable (`DECODE_MODES_FORCED_RULE`): `kDecodeModesForced[MODE]
= ROWS` on the module that defines `MegaMoESolutionAdapter`, set before the config and the launch objects are built
and restored after; MODE is `fused_stage2`, `logical_inter`, `pipelined_dispatch` or `split_hot_experts`, on for calls
of 1..ROWS rows a rank, `0` off, a mode not given left to the tree; ROWS a non-negative integer, each mode once. A tree
without the hook (TokenSpeed ed1e16ac and earlier) is refused, naming the tree: force `TOKENSPEED_PETIT_<MODE>=N` in
the environment there; so is a MODE the hook's module file never names in quotes (the tree reads no such key, e.g. a
tree whose logical width is unconditional; test `test_force_decode_modes_refuses_a_mode_the_tree_never_names`). The info line ends with `forced_decode_modes=MODE=ROWS;...` (sorted by mode) when a mode is
forced, and is unchanged otherwise. The parse, label and setter are shared with `../petit-layer/petit_layer.py
--force-decode-mode` (tests `test_force_decode_mode_parses_mode_rows_words`,
`test_force_decode_mode_applies_to_petit_launch_only`, `test_petit_launch_forces_decode_modes_through_the_trees_hook`,
`test_petit_launch_refuses_to_force_on_a_tree_without_the_hook`).

`compile_check.py petit-matrix` (`PETIT_MATRIX_RULE`) is the off-path matrix of a Petit change, r3-p6rd's
`matrix.sh` / `matrix-read.sh` folded into the owner: `--side LABEL TREE [VAR=VALUE ...]` names each tree and switch
set, `--pair A:B[@LO-HI]` each comparison (B against A, only on the cases of LO <= ROWS <= HI when given), `--case
PROFILE,EP,ROWS` or `--cases FILE` (`PROFILE EP ROWS` lines) the calls. Each case is compiled once for each side a
pair covering it names, as `compile --kernel petit_launch --capacity C` (`--capacity`, default 32768), in a fresh
Triton cache `DIR/tc-LABEL-CASE`, with the caller's environment less every `TOKENSPEED_*` variable plus the side's
switches (`--jobs N` at once). `DIR` (`--out`) keeps `LABEL-CASE.s` (the first launch), `.info` (compile's line) and
`.MegaMoEStage2.amdgcn` / `.MegaMoECombine.amdgcn` from the cache (`CASE` is `PROFILE-epEP-ROWS`), r3-p6rd's names,
so `--reuse` (compile only the cases whose `.info` is missing) reads a kept matrix as it is; `--drop-caches` removes
each cache after its listings are copied. It prints one line a case, `CASE B:FIRST/STAGE2/COMBINE args=same|DIFF ...`,
each part `same` (`compare`'s identical), `absent` (neither side has the launch: the decode modes' fused first launch
has no separate stage two) or `DIFF`, and `args` comparing the `.info` lines without `compile_s`. Run it under
`board/no-gpu/no-gpu-run` (its compiles inherit it). E.g. r3-p6rd's 11-case matrix:

```bash
board/no-gpu/no-gpu-run -- python3 tokenspeed/cpu-tests/compile_check.py petit-matrix --out "$W/matrix" --jobs 3 \
  --side base "$W/trees/base" --side p6rd-unset "$W/trees/p6rd" \
  --side p6rd-0 "$W/trees/p6rd" TOKENSPEED_PETIT_PROMPT_ROUTE_I8=0 --side rows-unset "$W/trees/rows" \
  --side base-ps2 "$W/trees/base" TOKENSPEED_PETIT_PROMPT_STAGE2=1 \
  --side rows-unset-ps2 "$W/trees/rows" TOKENSPEED_PETIT_PROMPT_STAGE2=1 \
  --pair base:p6rd-unset --pair base:p6rd-0 --pair base:rows-unset --pair base-ps2:rows-unset-ps2@1025-32768 \
  --cases "$W/cases.txt"
```

Tests: `test_petit_matrix_compiles_each_side_once_a_case_and_compares_the_pairs` and
`test_petit_matrix_failures_and_usage`, on stand-in trees (no TokenSpeed import).
`compile_check.py compare A.s B.s` is generic: it compares the
instruction lines of any two AMDGCN listings (no directives, labels, comments or debug lines), e.g.
to show a switch-off kernel is unchanged between two trees, and exits 1 when they differ; `--diff` also prints the
differing instruction lines after the verdict line, `-` the first listing's and `+` the second's, in stream order (a
unified diff of the two instruction streams without context: `diff_lines`; test
`test_cli_compare_diff_prints_the_differing_instruction_lines`). Listings that differ
only in the immediates a `tl.device_assert` message's source path and line put into code (inside
`__triton_assert_fail`, as message bytes, or in the block that calls it, as its length; `ASSERT_SITE_RULE`) get
their own verdict, `same-but-assert-site`: `compare` prints `verdict=same-but-assert-site`, `compare-dirs` lists
them apart and counts them in its summary line (`same-but-assert-site A, ` before `differ`, only when A > 0);
never identical (exit 1; test `test_compare_tells_an_assert_sites_path_and_line_from_code`). Run
`compile` under `board/no-gpu/no-gpu-run` too; `test_compile_check.py` tests the comparison, the
usage against the kernel list, the TokenSpeed requirement message, the AMDHSA metadata fields
`mxfp8_decode` reads and its `--mnk`/`--config` usage, `mxfp8_large`'s (3 ints, `--fp32-scales` without
`--config`) and, with `COMPILE_CHECK_TS_SRC`, its 256x256 and 128x128 compiles on that tree, which GEMMs take
`--mnk`, `--config`, `--groups` and `--quant-out` and that they reach the compile, with `COMPILE_CHECK_TS_SRC` that
`mxfp8_large` and `mxfp8_grouped` (450 rows quantized, 22,408 rows) compile without spills on the tree (or, without
`grouped.py`, that the tool refuses `mxfp8_grouped`, the test then skipped), that `dsv41_selected`'s and `dsv41_dense_prefill`'s
options apply to them only (and their defaults), that `dsv41_dense_prefill` runs the tree's own launcher under
either the dsv41 or the legacy dsv4 names (a fake tree of each), with `COMPILE_CHECK_TS_SRC=<TokenSpeed tree>` that the
tree's persistent mode compiles under `no-gpu-run` (the persistent kernel, grid 256), or, for a tree without the mode,
that the tool refuses it, the test then skipped (skipped without the variable), and the Petit options: both `_megamoe_config` forms, the stage-1 tiles, and `--ep`/`--capacity`/`--stage1-tile` refused
on the other kernels.

```bash
board/no-gpu/no-gpu-run -- python3 tokenspeed/cpu-tests/compile_check.py compile --ts-src "$TREE" \
    --kernel stage2 --asm-out stage2.s
board/no-gpu/no-gpu-run -- python3 tokenspeed/cpu-tests/compile_check.py compile --ts-src "$TREE" \
    --kernel stage1 --ep 8 --capacity 32768 --stage1-tile m64w8 --asm-out stage1-ep8-32768-m64w8.s
board/no-gpu/no-gpu-run -- python3 tokenspeed/cpu-tests/compile_check.py compile --ts-src "$TREE" \
    --kernel mxfp8_decode --mnk 6,5120,4096
board/no-gpu/no-gpu-run -- python3 tokenspeed/cpu-tests/compile_check.py compile --ts-src "$TREE" \
    --kernel mxfp8_large --mnk 600,5120,8192 --config 128,128,1 --asm-out wo-b-128x128.s
board/no-gpu/no-gpu-run -- python3 tokenspeed/cpu-tests/compile_check.py compile --ts-src "$TREE" \
    --kernel mxfp8_grouped --mnk 450,1024,4096 --quant-out --asm-out wo-a-450.s
board/no-gpu/no-gpu-run -- python3 tokenspeed/cpu-tests/compile_check.py compile --ts-src "$TREE" \
    --kernel dsv41_selected --rows 768 --heads 64 --asm-out selected.s
board/no-gpu/no-gpu-run -- python3 tokenspeed/cpu-tests/compile_check.py compile --ts-src "$TREE" \
    --kernel dsv41_selected --rows 768 --heads 64 --waves --asm-out selected-waves.s
board/no-gpu/no-gpu-run -- python3 tokenspeed/cpu-tests/compile_check.py compile --ts-src "$TREE" \
    --kernel dsv41_dense_prefill --rows 512 --width 128 --kv-rows 2097152 --asm-out dense-prefill-2gib.s
```

`compile_check.py compile --kernel mxfp8_large --b-preshuffled` lists the four-wave 128x256 tile on the preshuffled
weight (`gemm/mxfp8/psh_tile.py`, `launch=gluon_mm_mxfp8_psh_gfx950` in the output line) where a tree selects it for
the row count (`mm._PSH_TILE_ROWS`); elsewhere the large-tile kernel as before.

`compile_check.py flydsl-meta ARTIFACT.pkl ... [--json]` prints the resources of kernels aiter JIT-compiled with
FlyDSL (vLLM's dense MXFP8 GEMMs) from their cache entries (`<HOME>/flydsl-runtime/<entry>/<hash>.pkl`, e.g. under
`bench-lease.py`'s `home-vllm`): kernel name, VGPRs, AGPRs, SGPRs, spills, scratch and LDS bytes, waves a workgroup,
waves a SIMD its VGPRs allow (512 a SIMD lane) and workgroups a CU (VGPRs and 160 KiB of LDS). It reads the
pickle's compressed IR with `pickletools`, loading no FlyDSL class, so it runs without the image's Python.

`compile_check.py facts LISTING.s [--region NAME=FILE_REGEX ...] [--inherit FILE_REGEX] [--loops] [--phases] [--json]` is generic
too: for any AMDGCN listing with `.loc` lines (e.g. one `CPU_TESTS_ASM_DIR` wrote) it prints the kernel's
resources (VGPRs, AGPRs, total, SGPRs, VGPR/SGPR spills, scratch bytes, LDS bytes, occupancy in waves a SIMD,
code bytes) and the static instruction mix of the whole kernel and of each `--region`: vector memory loads by
kind and width (`buffer_load_ubyte` .. `dwordx4`, `global_load_*`) and the bytes a lane loads, stores,
`s_waitcnt` (with `vmcnt`, with `vmcnt(0)`), MFMAs (scaled and plain) and loaded bytes a lane per MFMA,
waterfall-wrapped loads (a load right after `s_and_saveexec`, i.e. a buffer resource the compiler could not
prove uniform), `v_readfirstlane`, VALU (`v_*` except MFMAs), SALU (`s_*` except scalar memory, `s_waitcnt` and
`s_nop`), SGPR-spill traffic (`v_readlane` / `v_writelane`), AGPR copies, `s_nop`, and VGPR-spill traffic
(`scratch_ops`, the scratch loads and stores, and `scratch_ops_in_mfma_stream`, those with an MFMA among both the 16
instructions before and the 16 after: a spill or reload inside a matrix loop's body rather than in its setup or
epilogue). An instruction belongs to
the region of the latest `.loc` whose source file name matches the region's regex; a `.loc` in a file matching
`--inherit` (default Triton's language files `standard.py|core.py|_triton`) keeps the current region, a `.loc`
in any other file ends it. `--json` prints one object (`resources`, `kernel`, `regions`) instead of one line
each. `--loops` adds each innermost loop's mix (`LOOP_RULE`: the lines from a label the compiler comments
`=>This Inner Loop Header`, on its line or the comment line after it, to the last branch back to it, one
iteration's static counts; when LLVM lays the latch out before the header, a label commented
`in Loop: Header=<the header's block>` above it, from that latch to the last branch back to the latch) with its
`s_barrier` count, LDS reads by kind and the `vmcnt` values its waits use: a K loop's VMEM, barriers and waits
before and after a change (e.g. the gfx950 MXFP8 decode GEMM's per-lane scale byte loads against LDS-staged
scales). `--phases` (`PHASE_RULE`, a listing with exactly one innermost loop, else a usage error) adds the same
mix, with `s_barrier` and LDS accesses by kind, for the prologue (the instructions before the loop), the loop and
the epilogue (after it): work a change moved out of a kernel's prologue or epilogue while its loop stayed the same
(e.g. the dsv41 FP8 prefill's q quantization ahead of its gather ring, r3-p1). `test_compile_check.py` checks the
regions, the inherited and ending files, the counts, a loop's bounds (also with the latch before the header), the
phases and the usage errors on small listings. E.g. the decode monokernel's MXFP4 expert stages:

```bash
python3 tokenspeed/cpu-tests/compile_check.py facts "$LISTING" --region ug='decode_stage1\.py' \
    --region down='decode_stage2\.py' \
    --inherit 'decode_common\.py|front\.py|standard\.py|core\.py|_triton|mailbox\.py|schedule\.py|trace\.py|k2\.py'
```

`compile_check.py route --ts-src TREE --shape NAME=N,K [--shape ...] [--rows LO-HI] [--json] [--b-preshuffled] [--configs]
[--outside MODULE:TABLE [--spans]]` lists, without a
device and without compiling, which kernel TREE's `gemm.mm` selects for a canonical UE8M0 MXFP8 call (E4M3 codes
with `[M, K/32]` uint8 scales against an E4M3 `[N, K]` weight with `[N, K/32]` scales, BF16 out) at every row of
`--rows` (default 1-1024): `mm`'s own `_mm_traits` and `_gemm_format_signature` (block size `[1, 32]`), then the
registry's `select_kernel` on the gfx950 stand-in, so every registered kernel's row filter and priority counts (the
decode kernel, the skinny Triton kernel, the large-tile kernel); where the large-tile `gluon_mm_mxfp8_gfx950` wins,
also the tile and K splits `_native_launch_config` picks (`ROUTE_RULE`). One line per run of consecutive rows with
one kernel and tile (`NAME N,K rows LO-HI kernel=K tile=BMxBN splits=S[-S2]`; `--json` a list). It names the rows a
change to one kernel or tile acts on, e.g. the 256x256 tile's decode rows (`decode_floor.py --gemm-delta-rows`).
With `--b-preshuffled` each weight the tree's load would preshuffle (`N % 16 == 0`, `K % 32 == 0`, a large-tile
shape: what `TOKENSPEED_DSV41_MXFP8_PRESHUFFLE=1` does to every projection at a server's weight load, where the switch
acts) carries TokenSpeed's preshuffled mark, so the preshuffled weight's own decode buckets count, a large-tile row
that the tree's `mm.psh_tile_config` takes prints `tile=128x256psh-gG-bB splits=1` (group size, stages), and a marked
shape's lines end ` preshuffled` (`--json`: `"b_preshuffled"` in each run); without it the output is unchanged
(`test_route_b_preshuffled_marks_the_weights_the_load_preshuffles`).
With `--configs` a run also carries what the default prints as `-`: a decode-kernel row's config, the one the tree's
`decode._choose_config` picks for UE8M0 scales (`tile=dec<BLOCK_M,BLOCK_N,BLOCK_K,WARPS_M,WARPS_N,NUM_BUFFERS,SPLIT_K,NUM_XCDS>
splits=<SPLIT_K>`, the marked weight's with `--b-preshuffled`), and on a tree without `_native_launch_config` (before
TokenSpeed `aa21aedf`) a large-tile row's `MXFP8_BLOCK_M x MXFP8_BLOCK_N` tile with `_mxfp8_num_splits`' splits, so
two trees' whole MXFP8 selections (an off switch against the commit before its feature) compare line for line; without
it the output is unchanged (`test_route_configs_names_each_rows_config`).
Each run ends in the MXFP8 launch flags its rows launch with beside `main`'s, only where on (`LAUNCH_FLAGS_RULE`; `--json` `launch_flags`): ` lds-scales` (T1c, `LDS_SCALES`) and ` scale-chunk=C` (T5a, `SCALE_CHUNK` > 1) on the decode kernel, ` desc-walk` and ` quadrant-store` (T5b) on the 256x256 tile, read from the tree's `decode._lds_scales`/`_scale_chunk` with `dep8_regions.uses_launch_options` and `mm._large_tile_launch_options` (or a937d3a1's `TOKENSPEED_MXFP8_*` switches, read once from route's environment). Rows a region leaves to `main` therefore print `main`'s line, and a tree without the flags (`main` `2e9b2d76`) prints what it did before (`test_route_prints_the_mxfp8_launch_flags_where_they_are_on`). A large-tile row (not the preshuffled 128x256 tile) of a tree whose `mm.py` has `_nt_store_launch_option` (r3-gemm's P2n, `TOKENSPEED_DSV41_MXFP8_NT_STORE`) also ends in ` nt-store` where that function, called with the row's M, N, K and splits and UE8M0 scales, gives `NT_STORE_ALLOWED` (`NT_STORE_RULE`; `test_route_prints_nt_store_where_the_trees_option_gives_it`); a tree without it prints what it did before.
With `--outside MODULE:TABLE` (`OUTSIDE_RULE`) each `--shape` routes only the rows of `--rows` that TREE's region
table `TABLE` (a `tokenspeed_kernel.regions` `RegionTable`, imported from `MODULE` of TREE, e.g.
`tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp8.dep8_regions:DEP8_MXFP8_REGIONS`) leaves to `main`: the table's
`outside_spans` for the key (the stand-in platform's tag, any model and layout, the shape `(N, K)`), each span routed on
its own so no run crosses a span's edge; `--spans` prints the spans instead (`NAME N K FIRST LAST`, one a line) and
routes nothing. `main`, which has no table, routed span by span at the head's `--spans` gives the lines the head's
`--outside` prints when `main`'s path is unchanged outside the region (the keep-both rule's check). A tree without
`tokenspeed_kernel/regions.py` is refused before anything of it is imported
(`test_route_outside_checks_its_option_and_tree`, `test_route_outside_spans_follow_the_table`).
`test_compile_check.py` checks its options and, with `COMPILE_CHECK_TS_SRC`, the runs on that tree. E.g.:

```bash
board/no-gpu/no-gpu-run -- python3 tokenspeed/cpu-tests/compile_check.py route --ts-src "$TREE" \
    --shape wq_b=32768,1280 --shape engram_wkv=25600,6144 --shape dspark_main_proj=5120,15360
```

`decode_config_diff.py OLD_decode.py NEW_decode.py [--extra N,K ...]` compares the gfx950 MXFP8 decode
GEMM's config selection between two revisions of its `decode.py`
(`tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/gemm/mxfp8/decode.py`, each read with
`git show REV:PATH`) without importing TokenSpeed: it executes only `DECODE_M_BUCKETS`, `MAX_M`,
`_DECODE_CONFIGS`, `_HEURISTIC_TILES`, `_MIN_PROGRAMS`, `_heuristic_config` and `_choose_config` from each
file's AST (annotations dropped, `triton.cdiv` stubbed) and evaluates `_choose_config(M, N, K)` of both for
every M in 1..`MAX_M` and every `(N, K)` key of either table plus `--extra` shapes (a shape that falls back to
the heuristic). A revision whose `_choose_config` takes `fp32_scales` (TokenSpeed `d64f2b0bb` on; its
`_FP32_DECODE_CONFIGS` is read too) is called with `fp32_scales=False`, the UE8M0 selection, as `compile_check.py
compile --kernel mxfp8_decode` does; an M whose bucket has neither a tuned config nor a heuristic tile (the buckets
past 256 rows without a tuned config, which the decode GEMM does not take) prints as `None`. It prints the keys
added and removed, one line per `(N, K)` (`table` or `fallback` in the new
revision, unchanged or the changed M buckets), each changed bucket's old -> new config and the list of
changed `(N, K, bucket)`, so a table edit can be shown to change only the cells it means to; exit 0 after the
report, 2 when a file lacks one of the names or the two revisions' buckets differ. `tools/py_ast_equal.py`
proves code unchanged; this evaluates what the selection returns when it did change.
`test_decode_config_diff.py` runs it on a reduced `decode.py` fixture (one added key changes one bucket, a
fallback shape and identical revisions change nothing, a missing name and different buckets exit 2, a revision
with `fp32_scales` against one without, a bucket without a tile is `None`).

```bash
F=tokenspeed-kernel-amd/python/tokenspeed_kernel_amd/ops/gfx950/gemm/mxfp8/decode.py
git -C "$TREE" show "$OLD_REV:$F" > old_decode.py
git -C "$TREE" show "$NEW_REV:$F" > new_decode.py
python3 tokenspeed/cpu-tests/decode_config_diff.py old_decode.py new_decode.py --extra 5120,1152
```

`v41_layout_probe.py TREE strides|packings FORMAT [--dspark] [--swa-pages N ...] [--span K]` reads DeepSeek V4.1's
KV-cache layout from a TokenSpeed tree's own planner without a GPU (under `board/no-gpu/no-gpu-run`; the import goes
through `cpu_standin.install()`): the recipe is `test/runtime/test_deepseek_v41_cache.py`'s fixture recipe `_recipe`
with cache format FORMAT (`v41`, or `v41_e4m3` where the tree has the E4M3 rows) and, with `--dspark`, three
DSpark draft stages (the served configuration). `strides` prints the page strides of layer 0's SWA field and the
ratio-2 (layer 2) and ratio-1 (layer 20) global fields in the recipe's own packing, the numbers a cache writer's bench
case needs to match the served arena (a bench suite holds them as constants; nothing in TokenSpeed checks them);
`packings` searches the pinned packings {SWA N, ratio-2, ratio-1, tail} that `recipes.plan.pack()` accepts at the
recipe's padding bound near N SWA pages a parent, ranked by the parent bytes a global token costs, and prints the
count and the best five. The pool's token capacity per format is TokenSpeed's own test
(`test_served_pool_token_capacity_by_cache_format` where the tree has the E4M3 rows), not this tool.
`test_v41_layout_probe.py` tests the search and the stride report on a stand-in planner, and with
`V41_LAYOUT_TS_SRC=TREE` runs `strides` on that tree.

```bash
board/no-gpu/no-gpu-run python3 tokenspeed/cpu-tests/v41_layout_probe.py "$TREE" strides v41_e4m3 --dspark
board/no-gpu/no-gpu-run python3 tokenspeed/cpu-tests/v41_layout_probe.py "$TREE" packings v41_e4m3 --dspark --swa-pages 2 3
```
