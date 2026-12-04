# serving/ — serving an inference engine for a measurement

Serving an inference engine for a measurement, independent of the engine: starting, checking and stopping a server
through a recorded process group, one job of server, clients and GPU admission windows, and the reference engines'
(vLLM, SGLang) recipes and serving configurations. TokenSpeed's own measuring tools are in
[`tokenspeed/serving/`](../tokenspeed/serving/README.md).

The tools here are ports of [lightseekorg/amd-tracking](https://github.com/lightseekorg/amd-tracking) at
`312e8f3099daeebd3105280acee3369d1f104b16` and the owners of these jobs. They use
amd-tracking's measurement records, EvalScope matrix and model configurations: set `AMD_TRACKING_ROOT` to an
amd-tracking checkout. GPU admission is the port here (`gpu_admission.py`). amd-tracking's `server-job.sh` (fault
watchdog, lease grace) runs the jobs emitted here unchanged.

| Path | Job |
| --- | --- |
| `manage_server.py` | amd-tracking `skills/inference_engine/benchmark/scripts/manage_server.py` (`start`, `status`, `stop`, `guard`, `run`, `run --config ... --emit-job`, `infx-acceptance`): its header lists the port's differences, among them `AMD_TRACKING_ROOT`, required outside amd-tracking. `run --config --recipe-root DIR` takes the configuration's recipe from `DIR/<model>/`, e.g. `recipes/` here; a reference-engine recipe's record names its engine, so the emitted job needs no `TS_BIN`, the `infx-agentic` clients scrape the engine's own `/metrics` (`AIPERF_REQUIRED_SERVER_METRIC_PREFIX` `<engine>:`) and must name that engine as `framework`. `run --config --client-duration NAME=SECONDS` runs an `infx-agentic` client with another AgentX profile duration (a probe, `agentx_probe.py`). Tests: `test_manage_server.py` (`SERVING_PORT_ORIGINAL_TESTS=1` also runs amd-tracking's own `manage_server` tests with the port in the original's place) |
| `gpu_admission.py` | amd-tracking `apps/shared/gpu_admission.py` (GPU admission: measurement and load windows, `rejudge`, `judge_gaps`, the sampler-gap and load-window rules), used by `manage_server.py`. The port's differences: its attribution's third pass (`drm-vram-importer`) counts an own process that maps memory our own GPU processes exported, such as the vLLM UMBP layouts' `umbp_standalone` once vLLM registers its KV cache with it, as ours (amd-tracking's called its KFD PID foreign, so every vLLM UMBP window read inadmissible); samples record each own process's fdinfo `drm-shared-vram`; `rejudge --window DIR` re-derives any recorded window's verdict without writing, beside the stored one; `rejudge --point P --kv-table FILE [--tokenspeed-source DIR]` re-derives a kept point's KV check against a kv-capacity table in amd-tracking's `config/kv-capacity/<model>.json` format, such as `config/kv-capacity/deepseek-v4.1-flash.json` here (DP2TP2 layouts amd-tracking's table has no entry for; `manage_server.py` still reads amd-tracking's). Tests: `test_gpu_admission*.py` (amd-tracking's, fixtures in `fixtures/gpu-admission/`) and `test_gpu_admission_importer.py` |
| `agentx_probe.py` | The fast probe of a full InferenceX AgentX point: an AgentX run of the same configuration with a 1200 s profile (`manage_server.py run --config C --client agentic-cN --client-duration agentic-cN=1200`) predicts the full point's total and output tok/s/GPU and P90 interactivity as InferenceX's metrics (its own code, `--inferencex` / `INFERENCEX_E2E`) over the records ended by t0 + 1200 s divided by the cut / full ratio full points at that concurrency had. Modes: `verify` (an aggregate recomputed from its `profile_export.jsonl`), `cut` (the metrics at cuts), `calibrate` (the ratios per concurrency), `predict` (a probe's prediction, with a warning when its speed is outside 0.75-1.25x the calibration points'), `validate` (leave-one-configuration-out errors per point and concurrency band, ranking agreement; `--estimator` the candidates it was chosen over: the plain cut, `steady` extrapolation, `calibrated-steady`), `bias` (where a full point's cut loses: ramp, steady and rest-of-profile token rates, the requests in flight at the cut, the cut's mean lengths). The cut is biased low by the ramp from an empty server, the requests in flight at the cut and the replay's fixed token mix over the hour; the docstring states the rule. Tests: `test_agentx_probe.py` (fixtures `fixtures/agentx-probe/`, cut with `tokenspeed/serving/fixtures/engine-logs/cut_aiperf_export.py --records`; needs `INFERENCEX_E2E`) |
| `capture-equivalence.sh` | Before/after equivalence of a tree's serving tools, no GPU and no server (amd-tracking `skills/inference_engine/benchmark/scripts/capture-equivalence.sh`, whose mode for an amd-tracking tree it keeps): capture each tree, extracted (`git archive`) at one path in turn, then compare. `--toolkit TK_TREE OUT` captures every `recipes/` layout's `--print-argv` over `RECIPE_CONC`, forced acceptance and the logging variants, and `manage_server.py run --config ... --emit-job` of every `config/<model>/` serving configuration (not `config/kv-capacity/`), all clients and each alone (needs `AMD_TRACKING_ROOT`, and `TS_SRC` a git checkout); `--decompose TK_TREE OUT` captures `tokenspeed/serving/e2e_decompose.py` and every `batch_log.py` mode and `--engine` on the fixtures, synthetic TokenSpeed logs and, optionally, a run directory per reference engine (`SGLANG_RUN` `SGLANG_CLIENT`, `VLLM_RUN` `VLLM_CLIENT`); `--emit MANAGE_SERVER OUT CONFIG...` captures `run --config C --emit-job` of the given configurations, all clients and each alone, by one `manage_server.py` (amd-tracking's or this port: capture both and compare, e.g. amd-tracking's TokenSpeed configurations; `EMIT_RECIPE_ROOT` for a toolkit configuration); `--compare OUT_A OUT_B [--all-records]` prints each record's verdict (an emitted job that differs is followed by its differing lines) (`same`, `same-run`: script digests only, `same-text`: engine_logs SETTINGS/PARTS text and traceback line numbers masked, `subset`: on changed fixtures, `differ:...`, `only-a/b`) and the counts, exit 0 when nothing differs. Tests: `test_capture_equivalence.py` |
| `recipes/reference-recipe-common.sh` | The part every reference recipe shares (amd-tracking `apps/inference_engine_benchmark/recipes/reference-recipe-common.sh`): `--print-argv` (argv lines, `env` lines and one JSON record line), and the router (`RECIPE_FRONTEND`) and sidecar (`RECIPE_SERVICE`) layouts InferenceX serves behind `vllm-router` / the SGLang Model Gateway with UMBP KV offload, supervised in the recipe's process group; the opt-in `RECIPE_STATE_DIR=DIR` (absolute; off by default, so every record is the published recipe's) runs an image runtime read only: after sourcing the runtime's `runtime.env` (which exports `HOME=<runtime>/rootfs/root`) it puts `HOME`, `XDG_CACHE_HOME`, `XDG_CONFIG_HOME`, `CARGO_HOME`, `CCACHE_DIR`, `AITER_JIT_DIR`, `FLYDSL_RUNTIME_CACHE_DIR` (aiter otherwise writes both into its package directory), `TRITON_CACHE_DIR`, `AMD_COMGR_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`, `TORCH_EXTENSIONS_DIR`, `VLLM_CACHE_ROOT` and `VLLM_CONFIG_ROOT` below `DIR`, seeds `DIR` once from the runtime (its HOME without `.cargo`, `.rustup`, `go` and build trees, e.g. SGLang's built Rust extensions; aiter's prebuilt JIT modules without `build/`; the FlyDSL cache), reads the runtime's rustup toolchains in place (`RUSTUP_HOME`), and records it as the record's `state`; give it with `--recipe-env RECIPE_STATE_DIR=DIR`, `TMPDIR` stays the caller's |
| `recipes/deepseek-v4.1-flash/{vllm,sglang}-dspark5-*.sh` | InferenceX's DeepSeek V4.1 Flash MI355X FP4 AgentX recipes (`inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/dsv41flash/{vllm,sglang}/mi355x-fp4-mtp/agentic.yaml` at InferenceX `d490919c996b5169a3e9345ae3c64e32ccfba357`), one file per layout, `RECIPE_CONC` the override block and `RECIPE_SYNTHETIC_ACCEPTANCE` InferenceX's forced acceptance, and two opt-in logging variants for the server-log breakdown (`tokenspeed/serving/e2e_decompose.py --engine`), off by default so the published recipe is unchanged and recorded as the variant's `log_detail` when set: SGLang `RECIPE_DECODE_LOG_INTERVAL=N` (`--decode-log-interval N`; 1 logs every decode round, the exact split) and vLLM `RECIPE_LOG_STATS_INTERVAL=N` (`VLLM_LOG_STATS_INTERVAL=N`, the stats lines' period): `vllm-dspark5-{tp2,tp4}.sh` and `sglang-dspark5-{tp2,tp4}.sh` (amd-tracking's, SGLang TP2 with its C=64 block), `vllm-dspark5-dp2.sh` (TP1 x DP2 behind vllm-router: `override_dp2_c128`, `override_dp2_umbp_c256` and `c384` with the UMBP DRAM KV-offload server) and `sglang-dspark5-dp2tp2.sh` (TP2 + DP2 attention behind the Model Gateway: `override_tp2_c32_dp`, `override_tp2_c64_dp`). Each runs on an image runtime from amd-tracking's `skills/inference_engine/recipe-discovery/scripts/prepare_runtime.py --kind image` (`VLLM_ENV_FILE`, `SGLANG_ENV_FILE`); `vllm-dspark5-dp2.sh` also needs `VLLM_ROUTER_PATH` (`pip install --target DIR vllm-router==0.1.14`). `<ENGINE>_ENGINE_WRAP` (e.g. `VLLM_ENGINE_WRAP="<toolkit>/profiling/prof.sh trace"` with `PROF_TRACE_OUT`, `PROF_TRACE_EXTRA`) puts a command before the engine's Python only, never the UMBP service or the router, for a rocprofv3 trace of the engine and its DP ranks; absent from `--print-argv` and the record. Tests: `test_reference_recipes.py` (every concurrency's argv and record, the logging variants off and on, `RECIPE_STATE_DIR` off and on in the record and on a stand-in runtime's start path, and the supervisor with a stand-in engine, `VLLM_ENGINE_WRAP` on the engine only) |
| `config/deepseek-v4.1-flash/agentic-*.json` | Serving configurations of InferenceX's published points served with those recipes: `agentic-vllm-dp2-umbp-c256.json` (448419), `agentic-sglang-dp2tp2-c64.json` (448180), `agentic-vllm-tp2-c64.json` (448424, `override_tp2_c64`), `agentic-vllm-dp2-c128.json` (448416, `override_dp2_c128`), `agentic-vllm-dp2-umbp-c384.json` (448422, `override_dp2_umbp_c384`); clients `smoke`, a 600 s AgentX smoke and the 3600 s InferenceX-length run (`--client` picks). The four vLLM ones give their host-memory need (`server.host_memory_need_bytes`, scope `host`): vLLM's `--engram-config {"cpu_offload":true}` pins the Engram tables (202.76 GB) split over the two ranks, 101,380,000,000 B a rank, and C=256 and C=384 add half the UMBP DRAM pool (449 GB), 325,880,000,000 B a rank; with `--recipe-env RECIPE_UMBP_DRAM_BYTES=X` give `--host-memory-need-bytes` 101380000000 + X/2. Tests: `test_manage_server.py` |

### Host memory at a server start (`manage_server.py`, `HOST_MEMORY_RULE`)

Every start records in `server.json` and `run.json` (`host_memory`, `server_time_zone`): the server's host-memory
need per rank, every host NUMA node's `/sys/devices/system/node/node*/meminfo` (MemTotal, MemFree, file pages,
SReclaimable, Shmem and the available estimate MemFree + Active(file) + Inactive(file) + SReclaimable) and
`/proc/meminfo`, each leased GPU's NUMA node (KFD topology io_link), the check and the time zone (the server
environment's `TZ`, else `/etc/localtime`: name, abbreviation, UTC offset), which the server's log timestamps use.

- **Need.** `--host-memory-need-bytes N` per rank (a configuration's `server.host_memory_need_bytes`), or `auto`
  (default): derived from the recipe's `--print-argv` record. For a TokenSpeed recipe with `--engram-host-table`,
  the checkpoint's Engram tables read from `model.safetensors.index.json` and the shard headers (rows x (dim +
  dim/32) bytes; rows / attention TP per rank for `--engram-host-table-layout sharded`, the table once per host for
  `shared`), plus 5 GB a rank for TokenSpeed's retraction-snapshot pool. The two-GPU DP2TP2 configurations
  (attention TP 1, sharded) pin the whole table on each rank: DeepSeek V4.1 Flash 1017's two tables
  (384,006,168 and 384,016,682 rows x 264 B) are 202.76 GB, so 207.76 GB a rank, 415.5 GB for the server. A
  reference-engine recipe needs 0 unless given (recorded, not checked); the vLLM configurations of 448424, 448416,
  448419 and 448422 give theirs (the configuration table above).
- **Before the spawn** the start is refused, status `host-memory-refused`, when a leased GPU's NUMA node cannot
  hold the need of its ranks plus a margin (5 % of the node's MemTotal, or `--host-memory-margin-bytes`), or the
  host's MemAvailable cannot hold every rank's need plus 5 % of its MemTotal. `--host-memory-scope host` checks
  the host alone, as does a start whose GPUs the KFD topology gives no NUMA node. The default checks the GPUs'
  nodes because ranks are not CPU-bound on ROCm (TokenSpeed binds NUMA-local CPUs on NVIDIA only) and a rank's
  host table is faulted where it runs: a load can stall on its GPUs' node while the host has memory to spare.
- **During the load** (spawn to readiness) the start is stopped, status `host-memory-stalled`, when a leased GPU's
  node has less MemFree than the need still to pin there (the need less the server group's RssAnon + RssShmem)
  plus the margin and, at the group's growth over the last `--host-memory-stall-seconds` (300 s; 0 turns it
  off), the rest cannot be pinned before the readiness deadline, so a stalled load ends then instead of at the
  readiness timeout.
- **Re-queue.** Both end `run` (and `start`) with exit status **76**, which `server-job.sh` and the GPU lease
  pass on; `run.json` has `status` `host-memory-refused` or `host-memory-stalled` and `error` the one-line reason
  (`host-memory: node N available A GB < need Rx P GB + margin M GB (MemFree F GB)` and the like). Re-queue
  such a job; any other non-zero status (1: `failed`, `server-died`, `client-failed`, a startup timeout, ...) is a
  server or client failure.

`stop` (and every stop of `run`) waits, at most `--vram-release-seconds` (60 s), after the group is gone until
none of the group's KFD processes (attributed by DRM VRAM before the stop) holds VRAM on the server's GPUs,
recorded in `server.json` / the stop result as `vram_release` (KFD frees a stopped rank's VRAM a few seconds after
the process is gone).

A TokenSpeed job (amd-tracking's serving configurations, e.g. `agentic-dp2tp2-fp8-mixed-gate10-16.json`, with
amd-tracking's recipes, the default `--recipe-root`) exports `SMG_ZMQ_SOCKET_DIR=${TMPDIR:-/tmp}/smg-zmq-<server port>`
(TokenSpeed's and the SMG gateway's IPC sockets; their default `/tmp/smg-zmq-<uid>` is shared by every job of the
user) unless its environment sets one, and refuses (exit 2) a directory longer than 80 bytes, whose socket paths
would pass the AF_UNIX limit.

A reference-engine job, emitted and run under the host's GPU lease:

```bash
AMD_TRACKING_ROOT=$AMDT python3 serving/manage_server.py run --config serving/config/deepseek-v4.1-flash/agentic-vllm-dp2-umbp-c256.json \
  --recipe-root serving/recipes --model-path $MODEL --tokenspeed-source $TS --inferencex $INFX --env-file $ENV_FILE \
  --run-dir $OUT/job --emit-job $OUT/job.job --server-port 32300 --client smoke --client smoke-agentic-c256
GPU_LEASE_COUNT=2 <locked-job.sh> $OUT/rec $AMDT/skills/inference_engine/benchmark/scripts/server-job.sh $OUT/job.job $OUT/job
```
