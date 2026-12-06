# TokenSpeed

Work that depends on TokenSpeed itself: installing it, driving and measuring its server, and
instrumenting its source. Generic pieces live in the cross-project subjects (`profiling/`,
`board/`, `agent/unattended/`); see the placement rule in the repository README.

| Path | Contents |
| --- | --- |
| `install.sh` | Install TokenSpeed's packages from a checkout into the system Python. It needs no GPU: its check finds where the packages resolve without importing them; `INSTALL_IMPORT_CHECK=1` also imports them, which touches the GPU, so run that under the caller's GPU lease. Test: `test_install.py` |
| `tokenspeed_triton_alias.py` | Import alias for TokenSpeed's Triton package |
| `tests-job.sh` | Run TokenSpeed test files as a GPU job (inside `board/leased-job.sh`): pytest per file from `<worktree>/tokenspeed-kernel` on the first leased GPU, or under `torchrun` on the first N on a loopback rendezvous (`--torchrun N`), or one pytest on the first N for a test that spawns its own ranks (`--gpus N`), `--select EXPR` (pytest `-k`), or only the collected test IDs (`--collect-only`, to compare a refactor's tests at base and head); one `results.txt` line per file with its pytest summary and the `tokenspeed`/`tokenspeed_kernel` files the same environment imports; refreshes the lease's idle grace while a file runs; stops every process a file's pytest started (also one in its own session, as WireDriver's engine) before it moves on or returns, under a child-subreaper reaper. Modes, exits and logs in its header. Test: `test_tests_job.sh` (no GPU) |
| `memgate-gates.json` | TokenSpeed's gate table for `board/memgate` (`GPU_HOLD_GATE_TABLE`): the start-up calls a guarded start waits at (`dist`, `weights`, `comm`, `kv`) and why each is gated. Tests: `test_memgate_gates.py` |
| [agentx](agentx/README.md) | Compare InferenceX AgentX results across engines and TokenSpeed features: throughput per GPU against P90 interactivity, one Pareto line per series, published dashboard rows beside them, and a CSV of every point (`agentx_frontier.py`) |
| [serving](serving/README.md) | Measure a running TokenSpeed server: fixed-batch decode, prefill, sustained multi-turn load, end-to-end decomposition, greedy-output comparison, server lifecycle, several serving configurations on one GPU claim (`claim_run.py`) |
| [petit-layer](petit-layer/README.md) | Time the Gluon Petit MoE layer (DeepSeek V4.1 Flash, EP4 with Petit's token exchange) alone on 4 (or 8) GPUs under `torchrun`, eager and CUDA graph, checked against TokenSpeed's distributed-test reference; Petit's own launch choice or forced producer-geometry and stage-1-tile candidates |
| [cpu-tests](cpu-tests/README.md) | Run TokenSpeed's Gluon Petit owner tests that need no GPU on a tree (checkout or `git archive` export), per switch set, under `board/no-gpu/no-gpu-run`; compile Petit (and A4W4 EP finalize, the gfx950 MXFP8 decode GEMM, and the gfx950 DeepSeek V4.1 selected attention, four- or eight-wave) kernels for gfx950 without a GPU and compare AMDGCN listings; compare the MXFP8 decode GEMM's config selection between two `decode.py` revisions without importing TokenSpeed |
| [step-timing](step-timing/README.md) | Test-only instrumentation that times each component of a decode step inside the captured graph |
