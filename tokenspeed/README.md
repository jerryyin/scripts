# TokenSpeed

Work that depends on TokenSpeed itself: installing it, driving and measuring its server, and
instrumenting its source. Generic pieces live in the cross-project subjects (`profiling/`,
`board/`, `agent/unattended/`); see the placement rule in the repository README.

| Path | Contents |
| --- | --- |
| `install.sh` | Install TokenSpeed's packages from a checkout into the system Python. It needs no GPU: its check finds where the packages resolve without importing them; `INSTALL_IMPORT_CHECK=1` also imports them, which touches the GPU, so run that under the caller's GPU lease. It stamps the commit the compiled packages were built from, and their directories' changes, as `tokenspeed-build.json` in the interpreter's purelib (`serving/manage_server.py` records it in run.json). With `CARGO_HOME` set, `$CARGO_HOME/bin` goes first on PATH and, when cargo is missing there and the checkout has the engine step, rustup installs into `CARGO_HOME` and `RUSTUP_HOME` (`--no-modify-path`; RUSTUP_HOME required) so nothing lands under `$HOME`. `INSTALL_CHECK_ONLY=1` installs and stamps nothing and runs only the check on what the first `python3` on `PATH` already has (e.g. a per-build venv), printing where each package resolves and the stamp. Test: `test_install.py` (rustup through a curl stub; the check-only mode with a stub python3) |
| `tokenspeed_triton_alias.py` | Import alias for TokenSpeed's Triton package |
| `tests-job.sh` | Run TokenSpeed test files as a GPU job (inside `board/leased-job.sh`): pytest per file from `<worktree>/tokenspeed-kernel` on the first leased GPU, or under `torchrun` on the first N on a loopback rendezvous (`--torchrun N`; `TESTS_JOB_MASTER_PORT=P` makes it a static rendezvous binding port P only, for a host that gives each user a port range), or one pytest on the first N for a test that spawns its own ranks (`--gpus N`), `--select EXPR` (pytest `-k`; a selection naming `graph_soak` defaults to `-rA` so a passing graph soak's per-rank end lines stay in the log, `SOAK_REPORT_RULE`), each file's run under a wrapper command (`TESTS_JOB_WRAP="CMD ARG..."`, logged, e.g. `profiling/prof.sh trace` so rocprofv3 traces every torchrun rank), or only the collected test IDs (`--collect-only`, to compare a refactor's tests at base and head); one `results.txt` line per file with its pytest summary and the `tokenspeed`/`tokenspeed_kernel` files the same environment imports and where `tokenspeed_kernel_amd` resolves (`absent` when it does not), with a line on stderr when that `tokenspeed` is not the worktree's (`TREE_RULE`: the worktree is only pytest's directory; its `python` directories go first on `PYTHONPATH` to test it); refreshes the lease's idle grace while a file runs; stops every process a file's pytest started (also one in its own session, as WireDriver's engine) before it moves on or returns, under a child-subreaper reaper. Modes, exits and logs in its header. Test: `test_tests_job.sh` (no GPU) |
| `memgate-gates.json` | TokenSpeed's gate table for `board/memgate` (`GPU_HOLD_GATE_TABLE`): the start-up calls a guarded start waits at (`dist`, `weights`, `comm`, `kv`) and why each is gated. Tests: `test_memgate_gates.py` |
| [agentx](agentx/README.md) | Compare InferenceX AgentX results across engines and TokenSpeed features: throughput per GPU against P90 interactivity, one Pareto line per series, published dashboard rows beside them, and a CSV of every point (`agentx_frontier.py`) |
| [serving](serving/README.md) | Measure a running TokenSpeed server: fixed-batch decode, prefill, sustained multi-turn load, end-to-end decomposition, greedy-output comparison, server lifecycle, several serving configurations on one GPU claim (`claim_run.py`) |
| [petit-layer](petit-layer/README.md) | Time the Gluon Petit MoE layer (DeepSeek V4.1 Flash, EP4 with Petit's token exchange) alone on 4 (or 8) GPUs under `torchrun`, eager and CUDA graph, checked against TokenSpeed's distributed-test reference; Petit's own launch choice or forced producer-geometry and stage-1-tile candidates; without a GPU, Petit's largest per-rank capacity per profile and EP size, what binds above it, and the exchange's physical memory per GPU (`petit_capacity_table.py`) |
| [cpu-tests](cpu-tests/README.md) | Run TokenSpeed's Gluon Petit owner tests that need no GPU on a tree (checkout or `git archive` export), per switch set, under `board/no-gpu/no-gpu-run`; compile Petit (at an EP size, per-rank capacity and stage-1 tile; and A4W4 EP finalize, the gfx950 MXFP8 decode and large-tile GEMMs and the grouped MXFP8 GEMM of DeepSeek V4.1's wo_a, DeepSeek V4.1's gfx950 mHC seam kernels, four-kernel or fused, and the gfx950 DeepSeek V4.1 selected attention, four- or eight-wave, and its dense-workspace prefill attention) kernels for gfx950 without a GPU and compare AMDGCN listings; compare the MXFP8 decode GEMM's config selection between two `decode.py` revisions without importing TokenSpeed |
| [kernel-outputs](kernel-outputs/README.md) | Write one TokenSpeed kernel's outputs for seeded inputs on one tree, for a byte comparison of two trees with `numerics/compare.py`: the gfx950 DeepSeek V4.1 dense prefill (`dsv41_prefill_outputs.py`, GPU) |
| [step-timing](step-timing/README.md) | Test-only instrumentation that times each component of a decode step inside the captured graph |

## Which smg-project/smg commit a tokenspeed-smg release was built from

TokenSpeed's gateway is the `tokenspeed-smg` wheel, built by maturin from the `bindings/python` package of
[smg-project/smg](https://github.com/smg-project/smg). Its sdist has that package's `pyproject.toml` and
`src/smg/` at the root, its `README.md` is the package's, and the gateway's own `model_gateway/README.md`
sits at `README.md` (maturin copies the readme a manifest names, `readme = "../README.md"`). Give
`tools/map_sdist_to_commit.py` those moves (a blob-less clone of smg is enough; `--explain COMMIT` takes the
same four flags):

```bash
git clone --filter=blob:none https://github.com/smg-project/smg.git "$SMG"
python3 tools/map_sdist_to_commit.py --repo "$SMG" --sdist tokenspeed_smg-VERSION.tar.gz --since DATE --top 8 \
  --remap pyproject.toml=bindings/python/pyproject.toml --remap README.md=bindings/python/README.md \
  --remap model_gateway/README.md=README.md --remap-prefix src/smg/=bindings/python/src/smg/
```
