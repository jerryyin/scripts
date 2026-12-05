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
| `manage_server.py` | amd-tracking `skills/inference_engine/benchmark/scripts/manage_server.py` (`start`, `status`, `stop`, `guard`, `run`, `run --config ... --emit-job`, `infx-acceptance`): its header lists the port's differences, among them `AMD_TRACKING_ROOT`, required outside amd-tracking. `run --config --recipe-root DIR` takes the configuration's recipe from `DIR/<model>/`, e.g. `recipes/` here; a reference-engine recipe's record names its engine, so the emitted job needs no `TS_BIN`, the `infx-agentic` clients scrape the engine's own `/metrics` (`AIPERF_REQUIRED_SERVER_METRIC_PREFIX` `<engine>:`) and must name that engine as `framework`. Every emitted job first checks the SHA-256 of `manage_server.py`, `gpu_admission.py`, the recipe, its measure tools and the `--kv-table` file against the emission's and exits 2 when one changed (re-emit it from a committed toolkit). `run --stall-seconds S` (or a configuration's `server.stall_seconds`; off by default) stops a client and the server, status `server-stalled`, when no server log grew for S s while the client ran: a server spinning on the GPU passes the lease's idle check. Under gpu-lease (`GPU_LEASE_GRACE_FILE`), a client of `run` with a deadline or a stall watchdog touches the grace file every 30 s while it runs (`LEASE_GRACE_RULE`; the client's `lease_grace` record), so AIPerf's export and InferenceX's aggregate after a full profile, minutes with the server idle at C=1024, are not stopped by the lease's 120 s idle watchdog. `run --config --client-duration NAME=SECONDS` runs an `infx-agentic` client with another AgentX profile duration (a probe, `agentx_probe.py`). `run --config --client-fast-warmup NAME` runs an `infx-agentic` client in InferenceX's fast mode (`AIPERF_EXPERIMENTAL_FAST=1`: a 1200 s profile and one warmup request per lane, `infx/bench/agentic/replay.py`) as the measured client `NAME-fast-warmup`, recorded in the emitted record (`client_fast_warmup`), the job header and `run.json` (`fast_warmup`, and `"warmup": "infx-fast"` in its entry of `points`); a configuration's client `env` may not set `AIPERF_EXPERIMENTAL_FAST` itself. A fast-warmup point is a screen, never a full InferenceX point. `run --config --client-warmup-requests NAME=N` (1 <= N <= 9) runs an `infx-agentic` client with N AgentX warmup (cache-pressure) requests per lane in place of the agentx preset's 10 through InferenceX's unpatched client (`AIPERF_EXTRA_INPUTS` '<the client's own words, else `ignore_eos:true`> --warmup-requests-per-lane N', which InferenceX splices into `agentx profile --extra-inputs`, and `AIPERF_EXPERIMENTAL_FAST=0`; `WARMUP_REQUESTS`) as the measured client `NAME-warmup-N`, composing with `--client-duration NAME=D` and refused with `--client-fast-warmup NAME`, recorded in the emitted record (`client_warmup_requests`), the job header and `run.json` (`warmup_requests`, and `"warmup": "per-lane-N"` in its entry of `points`, which `agentx_probe.py` and `reference_table.py` read as not the scenario's warmup); a configuration's client `env` may not put an agentx option (a `--` word) in `AIPERF_EXTRA_INPUTS` itself. A warmup-N point is a screen. `run --otlp-sink HOST:PORT` (`OTLP_SINK_RULE`) runs the job's trace receiver, `otlp_sink.py`, in its own process group from before the server's start to after its stop on every exit path (`run.json` `otlp_sink`: group, endpoint, exit, counters; spans in `RUN_DIR/otlp-traces.jsonl`); `run --config --otlp-sink` puts it on `127.0.0.1:<server port + 4>` (the recipes' block: +1 metrics or engine, +2 router metrics, +3 SGLang NCCL), gives the recipe `RECIPE_OTLP_TRACES_ENDPOINT=http://HOST:PORT/v1/traces` and measures `otlp_sink.py`; a recipe whose record does not name the endpoint (amd-tracking's) is refused. Tests: `test_manage_server.py`, `test_manage_server_stall.py`, `test_manage_server_lease_grace.py`, `test_manage_server_otlp_sink.py` (`SERVING_PORT_ORIGINAL_TESTS=1` also runs amd-tracking's own `manage_server` tests with the port in the original's place) |
| `gpu_admission.py` | amd-tracking `apps/shared/gpu_admission.py` (GPU admission: measurement and load windows, `rejudge`, `judge_gaps`, the sampler-gap and load-window rules), used by `manage_server.py`. The port's differences: its attribution's third pass (`drm-vram-importer`) counts an own process that maps memory our own GPU processes exported, such as the vLLM UMBP layouts' `umbp_standalone` once vLLM registers its KV cache with it, as ours (amd-tracking's called its KFD PID foreign, so every vLLM UMBP window read inadmissible); samples record each own process's fdinfo `drm-shared-vram`; `rejudge --window DIR` re-derives any recorded window's verdict without writing, beside the stored one; `rejudge --point P --kv-table FILE [--tokenspeed-source DIR]` re-derives a kept point's KV check against a kv-capacity table in amd-tracking's `config/kv-capacity/<model>.json` format, such as `config/kv-capacity/deepseek-v4.1-flash.json` here (DP2TP2, DP8EP8 and DP4EP4 Petit layouts amd-tracking's table has no entry for, and vLLM DEP8 C=1024, `agentic-vllm-dep8-c1024`, 163.76 GiB a rank; an emitted job's KV check reads it when it holds the configuration's layout, else amd-tracking's), the point's layout being the stem of the configuration its emit record names (`*.emit.json` or `emit.json`), else its emitted job's `# config:` header (`*.job`), with a warning on stderr when the point holds neither; when the point's `server-capacity.json` names no KV pool (a vLLM point kept before the vLLM lines were parsed) its kept server logs are re-parsed (`rechecked.capacity_from`). vLLM capacity (`VLLM_CAPACITY_RULE`): a log without TokenSpeed's `Cache profile` lines gives each engine core's `GPU KV cache size: N tokens` as a rank's token capacity and each `Available KV cache memory: X GiB` as a rank's KV pool (`vllm_kv_cache_tokens`, `vllm_available_kv_gib`, absent from a TokenSpeed record); a reference engine's kv-capacity entry names its `engine` and `image` in place of a TokenSpeed commit range and applies at any TokenSpeed commit (test: `test_gpu_admission_vllm_capacity.py`). `PLACEMENT_RULE`'s peer-row amendment: a PID is placed by its home GPUs, those where it holds more than 1 GiB (`placement_peer_max_vram_bytes` in the window meta), its rows of at most that on other GPUs ignored, so a vLLM DEP8 worker (its rank on one GPU, 2 MiB on each of its seven peers' GPUs) is that GPU's one own KFD PID where amd-tracking's placement aborted every DEP8 start; and a load window's small newcomers (no home GPU, absent before, in samples with no more KFD PIDs than our processes holding `/dev/kfd`) are ours by count (`placement-newcomer:gpu<N>`; vLLM's short-lived 2 MiB subprocesses). `rejudge --attribution drm-vram|placement` re-derives a kept point's windows, the load window included, under another attribution than the recorded one (`rejudged.attribution`). Tests: `test_gpu_admission*.py` (amd-tracking's, fixtures in `fixtures/gpu-admission/`), `test_gpu_admission_importer.py` and `test_gpu_admission_placement_peers.py` (fixtures `vllm-dep8-c1024-r9-c-vllm-{measure,load}`, cut from r9-c-vllm's kept DEP8 C=1024 point) |
| `agentx_probe.py` | The fast probe of a full InferenceX AgentX point: an AgentX run of the same configuration with a 1200 s profile (`manage_server.py run --config C --client agentic-cN --client-duration agentic-cN=1200`) predicts the full point's total and output tok/s/GPU and P90 interactivity as InferenceX's metrics (its own code, `--inferencex` / `INFERENCEX_E2E`) over the records ended by t0 + 1200 s divided by the cut / full ratio full points at that concurrency had. Modes: `verify` (an aggregate recomputed from its `profile_export.jsonl`), `cut` (the metrics at cuts, with each point's cut t0 as `t0_ns`), `calibrate` (the ratios per concurrency), `predict` (a probe's prediction, with a warning when its speed, cut output tok/s per server (per-lane progress at one concurrency), is outside 0.75-1.25x the calibration points' or its GPU count is not theirs), `validate` (leave-one-configuration-out errors per point and concurrency band, ranking agreement, the repeatability of the cut beside the full values' per configuration with 2+ repetitions; points need distinct directory names; `--estimator` the candidates it was chosen over: the plain cut, `steady` extrapolation, `calibrated-steady`), `bias` (where a full point's cut loses: ramp, steady and rest-of-profile token rates, the requests in flight at the cut, the cut's mean lengths), `pair FULL PROBE` (a probe's cut at T beside the full point's own cut at T, per metric probe / full − 1, with each point's warmup kind, records and span and its cut window in UTC, `cut_window` t0 and t0 + T (t0 the cut's own, from the records InferenceX loads; also printed), the window for `batch_log.py line-gaps --window` and `gpu_activity.py --window`; `--tolerance METRIC=FRACTION`, exit 1 outside: the check that a probe of InferenceX's fast warmup sees what the full point's first T seconds saw), `points ROOT...` (the validation set: every AgentX aggregate under the roots with its export beside it and a full-length profile, `--min-profile-s` 3000 by default, one row per distinct export SHA-256 with a kept copy named over a run directory's; `--paths` for labeling `CONFIG=`), `settle` (when a full point's metrics settle, `SETTLE_RULE`: bins over the warmup and the profile from t0, each with the server's completed-token rate and InferenceX's metrics of the requests issued in it, TTFT, ITL, lengths, prefix-cached share and requests in flight; the cut and bin settle times per metric within `--band`; the warmup's cold burst, every lane's first request on an empty prefix cache, and its share of the warmup; the point's load, warmup, profile and lease times from `run.json` and `lease/times.txt`; `--windows-out` the bins as `NAME=START,END` for `tokenspeed/serving/batch_log.py pressure` / `dp-spread --window`, the server state per bin; AgentX warmup requests are prefill only, one output token), `window` (one window `[t0 + s, t0 + s + T]`, `WINDOW_RULE` `issued`: what a profile begun s later would count, s = 0 the cut; `completed`: the records of both phases ended in it, tokens / T), `windows` (every `[s, s + T]` of every point against its hour, uncalibrated and calibrated leave one configuration out by concurrency or `--calibrate-by regime`, summarized per `--regime` and T with the shortest window within each `--within` band, the ranking per T with its misordered pairs and `--starts-table` fixed windows with the GPU hours of a run to s + T beside the full point's, `--point-rows` each point's errors for chosen windows), and the recipe (section "The AgentX recipe" below): `estimate` (a short probe's estimate of the hour per metric with its regime's error band, calibration, speed and collapse checks and GPU time), `ab` (two configurations over one window against the regime's resolution limit) and `evidence` (full points as the evidence `estimate` and `ab` state their errors from; `RECIPE_EVIDENCE` embeds r9-b-records' 17). Every point carries its warmup kind (`WARMUP_RULE`: the agentx argv in `benchmark_command.txt`, no `--warmup-requests-per-lane` = standard, `1` = fast, InferenceX's fast mode from `manage_server.py --client-fast-warmup`, `N` = `per-lane-N`; without the file, the label `manage_server.py` wrote in `run.json`'s entry of `points` for the measure, beside or above the aggregate (`infx-fast` = fast, `per-lane-N` from `--client-warmup-requests`); without a label, the aggregate's warmup records per lane): `calibrate` and `validate` refuse points of two kinds, `calibrate` records the kind, `predict` refuses a probe of another kind than its calibration's unless `--cross-warmup` (warned; only for a family whose `pair` check passed). The cut is biased low by the ramp from an empty server, the requests in flight at the cut and the replay's fixed token mix over the hour; the docstring states the rule. Tests: `test_agentx_probe.py` (fixtures `fixtures/agentx-probe/`, cut with `tokenspeed/serving/fixtures/engine-logs/cut_aiperf_export.py --records`; needs `INFERENCEX_E2E`) |
| `otlp_sink.py` | The job's OTLP/HTTP JSON trace receiver, standard library only (no collector is installed on the host and no toolkit, amd-tracking or campaign tool receives traces): `run --listen HOST:PORT --out FILE [--stats FILE]` serves `POST /v1/traces` (`SINK_RULE`), appends each span of an `ExportTraceServiceRequest` (the body TokenSpeed's `ts-control/src/trace.rs` POSTs, one span per finished request) to FILE as one line `{received_ns, post, peer, resource, scope, span}` and counts POSTs, spans, bytes and drops by reason (not JSON or not OTLP 400, protobuf or another content type 415, too large 413, another path or method 404/405) in the stats file, rewritten after each request; a peer's reset or dropped connection is counted by reason (`connection_errors`: `idle` between requests, nothing lost; `in-request` while a body is read or a reply written; `CONNECTION_RULE`), not printed as a traceback; SIGTERM flushes and exits 0. `summary FILE [--json]`: spans, POSTs, distinct and duplicate `gen_ai.response.id`, start time 0, events per span, error status, peers. `join [SPANS] [--point DIR] [--log LOG] [--aiperf PROFILE_EXPORT] [--json]` (`JOIN_RULE`): the spans against the server log's `ts_request_finished` rids (sets equal, fields equal, `ts_request_accepted`) and AIPerf's records on `x_request_id` = rid[:36] per phase (the unjoined records, the unjoined spans as smoke, cancelled or other), the event order, per phase first_token − AIPerf start − AIPerf TTFT, `tpot_ms` − AIPerf ITL, AIPerf end − span end and scheduled − AIPerf start (p10, median, p90 ms), tokens equal, and each request's DP rank where a log line names it (none does yet: the table says so); `--point` reads a kept point's three files. `manage_server.py run --otlp-sink` starts and stops it; `keep_point.sh` keeps its files. Tests: `test_otlp_sink.py` (join on spans of `trace.rs`'s shape), `test_manage_server_otlp_sink.py` |
| `reference_table.py` | InferenceX's published results for one model on one GPU, read live from its API or replayed from a saved read (`--replay`), each row bound to the recipe of the `--inferencex` checkout or, with `--bind-at-producer`, of its own producing commit; then measured points beside those rows: `--position TABLE_JSON --point DIR ... --toolkit DIR --dataset D --min-benchmark-duration-s S --min-repetitions N` (median and [min, max] over admissible repetitions, ratios, the same-cell verdict), `--cells` (each row beside the best configuration point), `--curve` (the curve rule, `CURVE_RULE`: any layout and GPU count, the line between adjacent measured concurrencies; a `--target`/`--context` turns it on), admissibility re-judged through an amd-tracking or toolkit tree's `gpu_admission.py rejudge` (`--admission-from` a git checkout, `--admission-kv-table`, `--samples`), commits pooled (`--equivalent-*`), screen cuts (`--profile-cut-s`), a reference engine's run beside its published rows (`--engine-point`, its ratios also of completed requests and the server GPU prefix-cache hit rate, from the aggregate's `server_metrics`), configurations drawn as one curve (`--curve-config`); `--budget TABLE_JSON --acceptance AL [--target ID ...] [--prefill-rate NAME=TOK_S ...]`, what a row asks of one GPU (`BUDGET_RULE`). The scenario is the caller's input. InferenceX's own owners (`infx.klaud.api`, `published_curve`, `published_metrics`, `Revision`) do each step; joining them for one model and GPU is this tool's. Moved from triton-investigations' dsv41-mi355-c64-384 campaign tools (last there at `2e357c92a655b01fc2737a8fa799ef6227256bf6`). Tests: `INFERENCEX_E2E=<InferenceX>/inferencex-e2e AMD_TRACKING_TREE=<amd-tracking> python3 -m unittest test_reference_table.py` (a test whose variable is unset is skipped, with the reason; `TOOLKIT_DIR` names another toolkit than this checkout) |
| `keep_point.sh` | Keeping one measured AgentX point of a `manage_server.py` run and its `locked-job.sh` record directory in the layout `reference_table.py --position`, `gpu_admission.py rejudge` and `agentx_probe.py` read, with `SHA256SUMS`; `--failed REASON` for a start that produced no aggregate, or no run.json (`failed.json`, listed as not admissible); the emit record always as `*.emit.json`, the name `gpu_admission.py` `point_layout()` reads; a traced run's `otlp-traces.jsonl`, `otlp-sink.json` and `otlp-sink.log` (`manage_server.py run --otlp-sink`) when present. Moved with `reference_table.py`. Tests: `FailedPoint` and `KeepPointEmitRecord` in `test_reference_table.py` |
| `same_but_paths.py` | Proving a `reference_table.py` edit behavior-neutral: `same_but_paths.py MINE REC [MINE_STDOUT REC_STDOUT]` compares a replayed output directory (and optionally its stdout) with a recorded one, every byte equal once each side's input locations (from its own `positioning.json` / `table.json`) are tokens; `same`/`DIFFERENT` per file, exit 1 on any difference. Moved with `reference_table.py`. Tests: `python3 -m unittest test_same_but_paths.py` |
| `prepare_runtime.py` | amd-tracking `skills/inference_engine/recipe-discovery/scripts/prepare_runtime.py` at `312e8f3099daeebd3105280acee3369d1f104b16` (a venv, Docker or unpacked-image runtime of an engine; `--kind image` fetches an image over the registry HTTP API, verifies every digest, unpacks it and writes `runtime.env`), identical to it but for one added mode, `--kind image --resolve-only` (the option, `resolve_image()`, its dispatch in `prepare()` and the image-mode usage error, which names it), and the image runtime's include shim (`build_include_shim()`, `image_env(..., include_shim)` and their call in `prepare_image()`, which records `include_shim`; every other path is amd-tracking's byte for byte): `--resolve-only` resolves the manifest for `--platform` and reads the image config (digests, layer count, compressed size, created date, labels, `Env`) without downloading a layer, to compare the images behind two recipe commits; an image whose Python is multiarch (`usr/include/<multiarch>/python3.X/pyconfig.h`) gets `RUNTIME/include-shim/<multiarch>/python3.X` linked to it and `runtime.env` puts the shim first on `CPATH`, so the image's gcc, which searches the host's `/usr/include`, builds Triton's launcher for the image's Python (a runtime unpacked before has no shim: the reference recipes add one at start). Tests: `test_prepare_runtime_resolve.py` (a fake registry; no network), `test_prepare_runtime_include_shim.py` |
| `capture-equivalence.sh` | Before/after equivalence of a tree's serving tools, no GPU and no server (amd-tracking `skills/inference_engine/benchmark/scripts/capture-equivalence.sh`, whose mode for an amd-tracking tree it keeps): capture each tree, extracted (`git archive`) at one path in turn, then compare. `--toolkit TK_TREE OUT` captures every `recipes/` layout's `--print-argv` over `RECIPE_CONC`, forced acceptance and the logging variants, and `manage_server.py run --config ... --emit-job` of every `config/<model>/` serving configuration (not `config/kv-capacity/`), all clients and each alone (needs `AMD_TRACKING_ROOT`, and `TS_SRC` a git checkout), and, for the TokenSpeed port in `recipes/`, the amd-tracking-tree mode's `ds-<layout>-*` records of each ported layout and the port's observability variants (`ds-<layout>-obs-*`); `--decompose TK_TREE OUT` captures `tokenspeed/serving/e2e_decompose.py` and every `batch_log.py` mode and `--engine` on the fixtures, synthetic TokenSpeed logs and, optionally, a run directory per reference engine (`SGLANG_RUN` `SGLANG_CLIENT`, `VLLM_RUN` `VLLM_CLIENT`, a TokenSpeed run or kept point `TS_RUN` [`TS_CLIENT`] at `TS_DECODE_LOG_INTERVAL`; every input's windowed `line-gaps --summary` and the `--gap-table` of the decompositions); `--emit MANAGE_SERVER OUT CONFIG...` captures `run --config C --emit-job` of the given configurations, all clients and each alone, by one `manage_server.py` (amd-tracking's or this port: capture both and compare, e.g. amd-tracking's TokenSpeed configurations; `EMIT_RECIPE_ROOT` for a toolkit configuration); `--compare OUT_A OUT_B [--all-records]` prints each record's verdict (an emitted job that differs is followed by its differing lines) (`same`, `same-run`: script and configuration digests and an emitted job's TOOL_SUMS digests only, `same-port`: a recipe's port elsewhere, a record differing only in its recipe and common paths and digests, a job equal once each side's recipe root is one token and other engines' sibling `*-common.sh` lines are left out (listed), `same-text`: engine_logs SETTINGS/PARTS text and traceback line numbers masked, `subset`: on changed fixtures, `differ:...`, `only-a/b`) and the counts, exit 0 when nothing differs. Tests: `test_capture_equivalence.py` |
| `recipes/reference-recipe-common.sh` | The part every reference recipe shares (amd-tracking `apps/inference_engine_benchmark/recipes/reference-recipe-common.sh`): `--print-argv` (argv lines, `env` lines and one JSON record line), and the router (`RECIPE_FRONTEND`) and sidecar (`RECIPE_SERVICE`) layouts InferenceX serves behind `vllm-router` / the SGLang Model Gateway with UMBP KV offload, supervised in the recipe's process group; the opt-in `RECIPE_STATE_DIR=DIR` (absolute; off by default, so every record is the published recipe's) runs an image runtime read only: after sourcing the runtime's `runtime.env` (which exports `HOME=<runtime>/rootfs/root`) it puts `HOME`, `XDG_CACHE_HOME`, `XDG_CONFIG_HOME`, `CARGO_HOME`, `CCACHE_DIR`, `AITER_JIT_DIR`, `FLYDSL_RUNTIME_CACHE_DIR` (aiter otherwise writes both into its package directory), `TRITON_CACHE_DIR`, `AMD_COMGR_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`, `TORCH_EXTENSIONS_DIR`, `VLLM_CACHE_ROOT` and `VLLM_CONFIG_ROOT` below `DIR`, seeds `DIR` once from the runtime (its HOME without `.cargo`, `.rustup`, `go` and build trees, e.g. SGLang's built Rust extensions; aiter's prebuilt JIT modules without `build/`; the FlyDSL cache), reads the runtime's rustup toolchains in place (`RUSTUP_HOME`), and records it as the record's `state`; give it with `--recipe-env RECIPE_STATE_DIR=DIR`, `TMPDIR` stays the caller's |
| `recipes/deepseek-v4.1-flash/{vllm,sglang}-dspark5-*.sh` | InferenceX's DeepSeek V4.1 Flash MI355X FP4 AgentX recipes (`inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/dsv41flash/{vllm,sglang}/mi355x-fp4-mtp/agentic.yaml` at InferenceX `d490919c996b5169a3e9345ae3c64e32ccfba357`), one file per layout, `RECIPE_CONC` the override block and `RECIPE_SYNTHETIC_ACCEPTANCE` InferenceX's forced acceptance, and two opt-in logging variants for the server-log breakdown (`tokenspeed/serving/e2e_decompose.py --engine`), off by default so the published recipe is unchanged and recorded as the variant's `log_detail` when set: SGLang `RECIPE_DECODE_LOG_INTERVAL=N` (`--decode-log-interval N`; 1 logs every decode round, the exact split) and vLLM `RECIPE_LOG_STATS_INTERVAL=N` (`VLLM_LOG_STATS_INTERVAL=N`, the stats lines' period) and `RECIPE_ITERATION_DETAILS=on` (`--enable-logging-iteration-details`: one line per engine step with its context/generation requests and tokens and, GPU-timed on the output worker, its elapsed time; both vLLM variants together record `log_stats_interval=N+iteration_details`): `vllm-dspark5-{tp2,tp4}.sh` and `sglang-dspark5-{tp2,tp4}.sh` (amd-tracking's, SGLang TP2 with its C=64 block), `vllm-dspark5-dp2.sh` (TP1 x DP2 behind vllm-router: `override_dp2_c128`, `override_dp2_umbp_c256` and `c384` with the UMBP DRAM KV-offload server) and `sglang-dspark5-dp2tp2.sh` (TP2 + DP2 attention behind the Model Gateway: `override_tp2_c32_dp`, `override_tp2_c64_dp`), and `vllm-dspark5-dep8.sh` (DEP8 on 8 GPUs, TP1 x DP8 with expert parallelism behind vllm-router: `override_dep8_c256`, `c512`, `c1024` at InferenceX `f848810587f66ca6c768aecfdfcff405bc1816f4`, AITER MegaMoE over MoRI, Engram in HBM across DP, the delayer prefill scheduler and amd_kernels; it needs the runtime of `vllm/vllm-openai-rocm:deepseek-v41-flash-8a13616@sha256:656af39d430c792ffaf5d3131f27b5f86667408ade313780a33b09b5968d0961`, the nightly-9c1d45c2 image refuses its argv; the router's own environment, `RECIPE_FRONTEND_ENV` of `reference-recipe-common.sh`, preloads the image's listen-backlog shim from `$RT_ROOTFS`). Each runs on an image runtime from `prepare_runtime.py --kind image` (`VLLM_ENV_FILE`, `SGLANG_ENV_FILE`); `vllm-dspark5-dp2.sh` and `vllm-dspark5-dep8.sh` also need `VLLM_ROUTER_PATH` (`pip install --target DIR vllm-router==0.1.14`). `<ENGINE>_ENGINE_WRAP` (e.g. `VLLM_ENGINE_WRAP="<toolkit>/profiling/prof.sh trace"` with `PROF_TRACE_OUT`, `PROF_TRACE_EXTRA`) puts a command before the engine's Python only, never the UMBP service or the router, for a rocprofv3 trace of the engine and its DP ranks; absent from `--print-argv` and the record. On the start path, when the image runtime's rootfs has multiarch Python headers (`usr/include/<multiarch>/python3.X/pyconfig.h`, e.g. the DEP8 image's Python 3.14) that no `CPATH` entry provides, the recipe links them into an include shim (`RECIPE_STATE_DIR/include-shim`, else a new directory below `TMPDIR`) and puts it first on `CPATH`, so the image's gcc, which searches the host's `/usr/include`, builds Triton's launcher (`hip_utils.c`) for the image's Python; the runtime is only read (logged as `recipe: include shim: ...`; absent from `--print-argv` and the record). Tests: `test_reference_recipes.py` (every concurrency's argv and record, the logging variants off and on, `RECIPE_STATE_DIR` off and on in the record and on a stand-in runtime's start path, the include shim on a stand-in runtime and, with `RECIPE_TEST_VLLM_RUNTIME=<an unpacked image runtime>`, the image's gcc compiling `#include <Python.h>` under it, and the supervisor with a stand-in engine, `VLLM_ENGINE_WRAP` on the engine only) |
| `recipes/deepseek-v4.1-flash/tokenspeed-dspark5-*.sh`, `recipes/tokenspeed-recipe-common.sh` | The TokenSpeed DeepSeek V4.1 Flash recipes (`ts serve` with DSpark, five drafts), ported from amd-tracking `apps/inference_engine_benchmark/recipes/` at `312e8f3099daeebd3105280acee3369d1f104b16`: the layouts the campaign configurations use (`tokenspeed-dspark5-{dp2tp2,tp2ep1,dp4ep4-petit,dp8ep8-petit}.sh`) and `../tokenspeed-recipe-common.sh` are amd-tracking's files unchanged; `tokenspeed-dspark5-common.sh` is amd-tracking's with the observability and serving-limit variants added, each off by default and adding no flag, env or `variant_id` item when off (its header has the citations in TokenSpeed `7a4ac505` and `8ff75853` and the pinned SMG gateways): `RECIPE_OTLP_TRACES_ENDPOINT=http(s)://HOST:PORT/PATH` with `RECIPE_TRACE_SAMPLE_RATIO` (default 1, (0, 1]) gives `--otlp-traces-endpoint URL --trace-sample-ratio R` (engine; one OTLP/HTTP JSON span per finished request, e.g. to `otlp_sink.py`), `RECIPE_LOG_REQUEST_STATS=on` `--enable-log-request-stats` (engine), `RECIPE_KVSTORE=R` drops `--disable-kvstore` and sets `--kvstore-ratio R` (engine), `RECIPE_REQUEST_TIMEOUT_SECS=N` `--request-timeout-secs N` and `RECIPE_DISABLE_RETRIES=on` `--disable-retries` (SMG gateway, after `--policy`; `ts serve` already disables retries itself, so the latter only states it), `RECIPE_DIST_INIT_ADDR=HOST:PORT` the engine's `--dist-init-addr` (its TCP store and control ports, so a job can keep them in its port block; in place of `DIST_INIT_ADDR` under attention DP, after `--attn-tp-size` without it); named at the end of `variant` and `variant_id` (the endpoint URL and the address in `variant` only), refusals exit 2. Every existing configuration's `--print-argv` with the port equals amd-tracking's in argv, env, variant, variant_id and layout (`capture-equivalence.sh` `same-port`). No configuration uses the port yet: `run --config C --recipe-root <toolkit>/serving/recipes` selects it. Tests: `test_tokenspeed_recipes.py` (every configuration of a ported layout in `config/`, amd-tracking's and `TOKENSPEED_SERVING_CONFIGS`'s directories against amd-tracking's record and start path, each layout under a variant matrix, each knob on, off and refused) |
| `config/deepseek-v4.1-flash/agentic-*.json` | Serving configurations of InferenceX's published points served with those recipes: `agentic-vllm-dp2-umbp-c256.json` (448419), `agentic-sglang-dp2tp2-c64.json` (448180), `agentic-vllm-tp2-c64.json` (448424, `override_tp2_c64`), `agentic-vllm-dp2-c128.json` (448416, `override_dp2_c128`), `agentic-vllm-dp2-umbp-c384.json` (448422, `override_dp2_umbp_c384`), `agentic-vllm-dep8-c{256,512,1024}.json` (448801, 448802, 448799, `override_dep8_c<C>`, 8 GPUs, `gpu_attribution` placement, no host-memory need: the Engram tables stay in HBM); clients `smoke`, a 600 s AgentX smoke and the 3600 s InferenceX-length run (`--client` picks). The four vLLM ones give their host-memory need (`server.host_memory_need_bytes`, scope `host`): vLLM's `--engram-config {"cpu_offload":true}` pins the Engram tables (202.76 GB) split over the two ranks, 101,380,000,000 B a rank, and C=256 and C=384 add half the UMBP DRAM pool (449 GB), 325,880,000,000 B a rank; with `--recipe-env RECIPE_UMBP_DRAM_BYTES=X` give `--host-memory-need-bytes` 101380000000 + X/2. Tests: `test_manage_server.py` |

### The AgentX recipe: a full point to admit a number, a short probe to choose and rank (`agentx_probe.py estimate`, `ab`)

A full InferenceX AgentX point is a server load, AgentX's warmup (every lane's cold ~190 k-token primer, then 10
cache-pressure requests per lane; 425-7,713 s here) and a 3,600 s profile. The warmup cannot be shortened without
changing what is measured, so a shorter run saves only profile time; the recipe below is how much, at what stated
error. Evidence: r9-b-records' 17 full points (`RECIPE_EVIDENCE`, listed at the end of this section), five regimes.

**When to use which.**

- **A number that positions a configuration** (against InferenceX's published rows, in a report): one full point,
  3,600 s profile after the standard warmup on a clean server start, admissible windows, kept with `keep_point.sh`,
  positioned with `reference_table.py --position`. Nothing below replaces it.
- **Choosing and ranking configurations** (a sweep, a change under test, a regime check): the short probe, the
  standard warmup and a profile of **2,400 s** (1,800 s at the wider band below), read by `agentx_probe.py estimate`
  (one configuration) or `ab` (two configurations at one concurrency and GPU count). Its estimate states its band and
  is never reported as a point.
- **Never a fast warmup.** InferenceX's fast mode (`--client-fast-warmup`, one warmup request per lane) starts the
  profile from another server state: against the full
  point's own first 1,200 s, total / output / P90 interactivity -5.1 / -12.9 / +9.3 % (C=64), -17.7 / -26.0 / -15.8 %
  (C=128), -31.2 / -37.3 / -1.5 % (C=256), -10.9 / -26.4 / +9.1 % (C=384), and it saves only 23 % against a
  standard-warmup 1,200 s probe (the cold primers stay; r5-fastpair, r9-b-warm-n0, r9-b-warm-n1). Fewer warmup
  requests per lane (`--client-warmup-requests NAME=N`, N 2-9) are unmeasured. `estimate` and `ab` refuse both.

**Commands, server start to estimate.** `TK` this toolkit, `AMDT` amd-tracking, `IX` InferenceX's `inferencex-e2e`,
`TS` the TokenSpeed source, `MODEL` the checkpoint, `ENV_FILE` the engine's runtime environment, `CFG` the serving
configuration, `C` its concurrency, `N` its GPU count, `PORT` the server port, `KEPT` where points are kept; the GPU
job runs under the host's lease wrapper `LOCKED_JOB` (here triton-investigations
`investigations/ep8-vs-tp8-mi355/tools/locked-job.sh`):

```bash
set -euo pipefail
J=$(mktemp -d)
# the probe: the configuration's own server and InferenceX client, standard warmup, 2400 s profile
AMD_TRACKING_ROOT=$AMDT python3 $TK/serving/manage_server.py run --config $CFG --model-path $MODEL \
  --tokenspeed-source $TS --inferencex $IX --env-file $ENV_FILE --run-dir $J/run --emit-job $J/job.job \
  --server-port $PORT --client agentic-c$C --client-duration agentic-c$C=2400 > $J/emit.json
GPU_LEASE_COUNT=$N GPU_LEASE_NAME=probe-c$C TOOLKIT_DIR=$TK $LOCKED_JOB $J/rec \
  $AMDT/skills/inference_engine/benchmark/scripts/server-job.sh $J/job.job $J/run
bash $TK/serving/keep_point.sh $J/run $J/rec agentic-c$C $KEPT/probe-c$C $J/job.job $J/emit.json
# the estimate of the hour, calibrated by full points at C (their regimes by point name)
python3 $TK/serving/agentx_probe.py --json $J/estimate.json estimate --probe $KEPT/probe-c$C/agentic-c$C.json \
  --probe-regime ep-healthy --regime ep-healthy=full-x,full-y \
  config-x=$KEPT/full-x/agentic-c$C.json config-y=$KEPT/full-y/agentic-c$C.json
# two configurations, one probe each, one window
python3 $TK/serving/agentx_probe.py ab --regime ep-healthy $KEPT/probe-a/agentic-c$C.json $KEPT/probe-b/agentic-c$C.json
```

A traced full point (TokenSpeed, the toolkit's recipe port): add `--recipe-root $TK/serving/recipes --otlp-sink
--recipe-env RECIPE_TRACE_SAMPLE_RATIO=1` to the `run` (one OTLP span per finished request into
`otlp-traces.jsonl`, kept by `keep_point.sh`). A full point is `--client agentic-c$C` without `--client-duration`.

**What `estimate` prints** (`RECIPE_RULE`): the probe's window `[0, D]` (`WINDOW_RULE` completed: the records that
ended in it, tokens / D; a probe's records ending by t0 + D are a full run's) per metric divided by the median
window / hour ratio of the full points that calibrate it: `--calibrate-by concurrency` (default) those at its
concurrency, never across the collapsing line (a regime label containing `collapsing`: r9-b-records found the C=1024
healthy point calibrated by the collapsing one off by orders of magnitude); `regime`, those of its `--probe-regime`;
`none`, or no full point given, the window itself with the uncalibrated band. Beside: the band (mean |error|, bias,
worst, n) that estimator had over the evidence's points of the regime (`recipe_bands()`, leave one configuration out)
and the hour within the worst error; P90 TTFT and median ITL of the window with their uncalibrated band; the speed
check (`predict_one()`, the probe's window output per server and lane against the calibration's median, and against
each calibration point, warned outside 0.75-1.25x: r9-c384 against r2-base-c384-r1 is 0.36x and its calibrated
[0, 1200] cut is -25 %); the collapse indicator (the window's P90 TTFT above 600 s: b7 1,258-1,607 s, every other
point at most 203 s); the run.json admission verdict; the GPU time of the probe beside a full point's (the same lease
with a 3,630 s profile). A full point given as the probe also gets estimate / its own hour - 1 (the live check).
`--evidence FILE` (from `agentx_probe.py --json FILE evidence --regime ... CONFIG=FULL...`) replaces the embedded
evidence, e.g. with new full points of a regime; `agentx_probe.py evidence` without points prints the embedded
evidence's tables.

**Stated error, per metric and regime** (estimate / hour - 1 over the evidence's full points, mean |error| / worst,
in %; n = points with a calibration partner; P90 TTFT and median ITL uncalibrated):

| regime (points) | window, calibration | n | total tok/s/GPU | output tok/s/GPU | P90 interactivity | P90 TTFT (uncal.) | median ITL (uncal.) |
|---|---|---|---|---|---|---|---|
| 2gpu-healthy (5) | [0, 2400] concurrency | 5 | 2.8 / +5.3 | 2.6 / +3.7 | 2.5 / -5.1 | 7.4 / -14.6 | 3.3 / +7.1 |
| 2gpu-healthy (5) | [0, 2400] none | 5 | 2.9 / -4.9 | 2.9 / -6.4 | 2.7 / +4.2 | 7.4 / -14.6 | 3.3 / +7.1 |
| 2gpu-healthy (5) | [0, 1800] concurrency | 5 | 4.5 / +7.2 | 6.6 / -8.4 | 2.5 / +3.8 | 13.3 / -25.5 | 4.8 / +11.2 |
| 2gpu-queueing (4) | [0, 2400] concurrency | 4 | 4.2 / -5.3 | 4.5 / -7.1 | 2.7 / -4.8 | 11.6 / +24.3 | 2.9 / +3.5 |
| 2gpu-queueing (4) | [0, 2400] none | 4 | 4.9 / -8.6 | 6.5 / -9.4 | 2.9 / +4.1 | 11.6 / +24.3 | 2.9 / +3.5 |
| 2gpu-queueing (4) | [0, 1800] concurrency | 4 | 9.8 / -14.7 | 10.4 / -14.8 | 3.4 / +6.5 | 27.9 / +46.1 | 5.3 / +7.4 |
| ep-healthy (3) | [0, 2400] concurrency | 2 | 1.0 / +1.0 | 2.1 / +2.1 | 2.4 / +2.4 | 11.7 / -18.0 | 1.4 / +2.8 |
| ep-healthy (3) | [0, 2400] none | 3 | 1.8 / -4.0 | 2.4 / -4.6 | 1.3 / -2.9 | 11.7 / -18.0 | 1.4 / +2.8 |
| ep-healthy (3) | [0, 1800] concurrency | 2 | 1.5 / +1.5 | 6.4 / +6.6 | 2.5 / +2.5 | 14.0 / -17.1 | 2.3 / +3.6 |
| 8gpu-collapsing (1) | [0, 2400] none (no partner) | 1 | 7.6 / -7.6 | 2.4 / -2.4 | 0.5 / +0.5 | 0.5 / +0.5 | 0.3 / -0.3 |
| 8gpu-collapsing (1) | [0, 1800] none | 1 | 8.2 / -8.2 | 4.0 / -4.0 | 0.4 / +0.4 | 19.3 / -19.3 | 0.6 / -0.6 |
| reference (4) | [0, 2400] concurrency | 4 | 4.0 / -8.2 | 2.5 / +3.3 | 2.1 / +4.3 | 3.0 / +6.2 | 3.4 / +5.6 |
| reference (4) | [0, 2400] none | 4 | 6.0 / -12.0 | 3.6 / -5.4 | 3.4 / -5.0 | 3.0 / +6.2 | 3.4 / +5.6 |
| reference (4) | [0, 1800] concurrency | 4 | 6.5 / -11.6 | 5.1 / +8.3 | 1.6 / -2.6 | 5.2 / +6.9 | 6.1 / +12.5 |
| all (17) | [0, 2400] concurrency | 15 | 3.3 / -8.2 | 3.0 / -7.1 | 2.4 / -5.1 | 7.7 / +24.3 | 2.7 / +7.1 |
| all (17) | [0, 2400] none | 17 | 4.2 / -12.0 | 3.8 / -9.4 | 2.5 / -5.0 | 7.7 / +24.3 | 2.7 / +7.1 |
| all (17) | [0, 1800] concurrency | 15 | 6.1 / -14.7 | 7.2 / -14.8 | 2.5 / +6.5 | 15.3 / +46.1 | 4.5 / +12.5 |

Regimes (r9-b-records, from the server logs): **2gpu-healthy** TokenSpeed on 2 GPUs at C=64-128, queues short or
none; **2gpu-queueing** C=256-384, KV pool filling through the hour, r9-c384 saturated (prefill-bound, Mix rounds only);
**ep-healthy** DP4EP4 / DP8EP8 at C=512-1024, queueing but not collapsing (44-112 decode rows per Mix round);
**8gpu-collapsing** DEP8 C=1024 baseline, 1-9 decode rows per Mix round while ~195 requests per rank wait; **reference**
vLLM and SGLang at C=64-384. Low against high concurrency: on two GPUs the 2,400 s window's worst rises from 5.3 %
(C <= 128) to 7.1 % (C >= 256) and the 1,800 s window's from 8.4 % to 14.8 %: the queueing servers keep filling
their KV pool and prefix cache until 1,800-2,100 s. Healthy against collapsing: the collapsing point's throughput is
7.6 % low uncalibrated and has no partner to calibrate it; its P90 interactivity is within 3 % of the hour from the
first 300 s (r9-b-records) and within 0.5 % at 1,800-2,400 s (its few running requests decode at full speed).

**GPU time per regime** (mean over the evidence's points; a probe is its full point's lease less the profile not run):

| regime | full point GPU-h | probe to 1,800 s GPU-h (saved) | probe to 2,400 s GPU-h (saved) |
|---|---|---|---|
| 2gpu-healthy | 2.57 | 1.56 (39 %) | 1.89 (27 %) |
| 2gpu-queueing | 3.52 | 2.50 (29 %) | 2.84 (19 %) |
| ep-healthy | 11.49 | 8.10 (29 %) | 9.21 (20 %) |
| 8gpu-collapsing | 26.93 | 22.86 (15 %) | 24.19 (10 %) |
| reference | 2.84 | 1.83 (36 %) | 2.16 (24 %) |
| all | 5.86 | 4.25 (28 %) | 4.78 (19 %) |

The warmup, not the profile, dominates the slow and collapsing servers' leases (9-64 % of a lease); no recorded
alternative shortens it without moving the measurement.

**A/B resolution** (`ab`, `AB_RULE`): B / A - 1 per metric over one window, no calibration; resolved only above the
regime's limit, the larger of the worst |window ratio / hour ratio - 1| over the evidence's pairs of different
configurations at one concurrency with a point in the regime and the window difference between the two repetitions of
one configuration (r1-m-c64-r1, r2-c64-diag-r2; their hours differ 4.6 / 4.4 / 16.5 %). Limit in % (pairs' worst, n;
repetition):

| regime | window | total tok/s/GPU | output tok/s/GPU | P90 interactivity | P90 TTFT | median ITL |
|---|---|---|---|---|---|---|
| 2gpu-healthy | [0, 2400] | 10.1 (10.1, 8; 2.7) | 4.3 (4.3, 8; 3.4) | 10.4 (6.6, 8; 10.4) | 24.3 (24.3, 8; 3.0) | 3.0 (2.9, 8; 3.0) |
| 2gpu-queueing | [0, 2400] | 6.1 (6.1, 6; 2.7) | 8.0 (8.0, 6; 3.4) | 10.4 (6.4, 6; 10.4) | 26.3 (26.3, 6; 3.0) | 4.7 (4.7, 6; 3.0) |
| ep-healthy | [0, 2400] | 3.9 (3.9, 2; 2.7) | 3.4 (2.4, 2; 3.4) | 10.4 (2.4, 2; 10.4) | 5.6 (5.6, 2; 3.0) | 3.0 (2.5, 2; 3.0) |
| 8gpu-collapsing | [0, 2400] | 3.9 (3.9, 1; 2.7) | 3.4 (2.4, 1; 3.4) | 10.4 (0.0, 1; 10.4) | 3.1 (3.1, 1; 3.0) | 3.0 (1.2, 1; 3.0) |
| reference | [0, 2400] | 10.1 (10.1, 9; 2.7) | 7.4 (7.4, 9; 3.4) | 10.4 (5.4, 9; 10.4) | 24.3 (24.3, 9; 3.0) | 4.5 (4.5, 9; 3.0) |
| all | [0, 2400] | 10.1 (10.1, 16; 2.7) | 8.0 (8.0, 16; 3.4) | 10.4 (6.6, 16; 10.4) | 26.3 (26.3, 16; 3.0) | 4.7 (4.7, 16; 3.0) |
| all | [0, 1800] | 17.9 (17.9, 16; 2.6) | 17.6 (17.6, 16; 4.3) | 9.1 (8.0, 16; 9.1) | 88.5 (88.5, 16; 5.8) | 8.3 (8.3, 16; 3.5) |

So one probe per configuration resolves a throughput difference above about 4-10 % (by regime) and a P90 interactivity
difference above about 10 %; a smaller one needs repetitions, or full points, which have the same repetition noise.
The 8-10 % total pair errors at [0, 2400] are the three TokenSpeed C=64 points against SGLang's (its window lags its hour more), output's 8.0 % a8-c256-k8 against r2-base-c256-r1; at [0, 1800] the saturated r9-c384 against the other C=384 points, 16.6-17.9 %.

**What tracing adds.** A traced run (`--otlp-sink`, `RECIPE_TRACE_SAMPLE_RATIO=1`) keeps one span per finished
request: the in-engine split (`scheduled`, `prefill_done`, `first_token`), cached prompt tokens and preemptions, joined
to AIPerf's records by request id; behind `ts serve`'s gateway a span's start time is 0 and no span carries the DP rank
(r9-b-trace). Expected cost, from code: about 1 µs per scheduler round and 1.4-1.6 KB per request (124-310 MB an hour at
DEP8 C=1024).

**Tracing, measured** (r9-b-traced: two 1,800 s probes of TokenSpeed `7a4ac505` at C=128 on 2 GPUs, standard warmup,
configuration `agentic-baseline-vllm-mimic-dp2tp2-c128.json` with `RECIPE_PREFILL_CHUNK=8192`, run at once on GPUs 0,1
(traced) and 4,5 (control); both screens, every window admissible, 0 ms KFD evictions in warmup and profile; kept points
r9-b-traced-t, `SHA256SUMS` SHA-256 `e32f0f6acc50c7edef3dab3696154bc82d1e349d3cde4ca10512fb15e2b1afb0`, and
r9-b-traced-u, `610307ba42d27deeda6e34d41a9c211252371a294c34a1d1fcfb8c2af407d50c`; full point a8-c128-k8,
`6877fadfef8bc16bd67b2a1cd0db8b5932275b2f44c2e9a8e118f8d4320d87a9`):

- **Nothing dropped.** The sink received 6,597 spans in 5,153 POSTs, 0 drops of every reason, 0 duplicate or missing
  rids; 6,597 = the log's `event=ts_request_finished` lines (and `ts_request_accepted`), the rid sets equal. Every
  AIPerf record joins to a span on `x_request_id` = rid[:36]: 6,540 of 6,540 (1,422 warmup, 5,118 profile); the other
  57 spans are 1 smoke request and 56 requests aborted at the profile end. `otlp-sink.log` holds `ConnectionResetError`
  tracebacks (1,750; the exporter resets its connection after a POST); no span is lost to them.
- **Volume.** 1,643 B per span on the wire (10,836,718 B / 6,597); over the profile 2.83 spans/s, 2.40 POST/s,
  4,668 B/s; a span reaches the sink 100.7 ms median after its end (max 112.2 ms).
- **Behind the SMG gateway** (`ts serve`): `startTimeUnixNano` is 0 in 6,597 of 6,597 spans and `tokenspeed.queue_ms`,
  `ttft_ms` and `total_ms` are absent; the events `scheduled` <= `prefill_done` <= `first_token` are in order in every
  span. Joined to AIPerf's `request_start_ns`, span `first_token` - start reproduces AIPerf's TTFT within -0.75 ms
  median [p10 -1.09, p90 -0.51] over 5,118 records, span `tpot_ms` equals AIPerf's ITL (0.00 ms), and input, output and
  cached tokens are equal in 5,118 of 5,118; client start to `scheduled` (gateway plus queue) is 2.08 s median
  [p10 0.44, p90 14.53]. No span carries the DP rank. `tokenspeed.preempt_count` is above 0 in 98.6 % of profile spans
  while the batch lines show `retract=0`: it counts something other than KV retraction; read `trace.rs` before using it.
- **Cost: not visible against run-to-run noise.** Per round, traced / control: rounds/s 0.997, full-budget (8,192-token)
  Mix round median 0.998-1.000, decode-only rounds in 16 matched (rank, batch, context) bins 0.989 median. InferenceX
  metrics over [0, 1800] (`agentx_probe.py window --rule completed`), total / output / P90 interactivity: traced /
  control 0.977 / 0.965 / 0.994, against control / a8-c128-k8 (run-to-run) 0.988 / 0.985 / 0.988 (rounds/s 0.977).
  The traced run completed fewer requests (5,035 against 5,161) at the same ISL. With a run-to-run spread of about
  1.5-3 % between probes, a 1 % cost needs about 2-9 pairs, so one pair bounds the throughput cost only to the noise
  (about 3 %); the per-round measures bound the engine cost to under about 1 %.

**The short probe, live** (r9-b-traced; the first live check, on two 1,800 s probes; no 2,400 s probe has been checked
live). [0, 1800] calibrated by concurrency (the median window / hour ratio of the other configurations' C=128 points,
r2-base-c128-r1 and r3-vllm-ref-c128: 0.9585 / 1.0175 / 0.9415), against a8-c128-k8's hour 137,168.15 / 1,194.439 /
16.7945 (total / output / P90 interactivity):

| probe | window [0, 1800] | estimated hour | estimate / hour - 1 | probe / full point's own [0, 1800] - 1 | lease (2 GPUs) |
|---|---|---|---|---|---|
| control (r9-b-traced-u) | 126,496.20 / 1,138.44 / 15.49 | 131,973 / 1,118.9 / 16.45 | **-3.8 / -6.3 / -2.0 %** | -1.2 / -1.5 / -1.2 % | 56.7 min (113.4 GPU-min), -34.7 % |
| traced (r9-b-traced-t) | 123,614.97 / 1,098.90 / 15.40 | 128,967 / 1,080.0 / 16.36 | **-6.0 / -9.6 / -2.6 %** | -3.4 / -4.9 / -1.8 % | 55.9 min (111.9 GPU-min), -35.6 % |
| a8-c128-k8 itself (full point) | 128,085.16 / 1,155.78 / 15.68 | | -2.6 / -4.9 / -0.9 % | 0 | 86.8 min (173.7 GPU-min) |

Both are inside the pooled band of this estimator (all (17), [0, 1800] concurrency: worst -14.7 / -14.8 / +6.5 %); the
traced probe's output error, -9.6 %, is outside the 2gpu-healthy row's worst (-8.4 %). The error is the calibration's
error on this configuration (a8-c128-k8's own window, -2.6 / -4.9 / -0.9 %) plus the probe's run-to-run difference from
the full point's same window. Other windows, control / traced: [0, 1200] by concurrency -7.1 / -16.4 / -5.2 % and
-9.2 / -18.6 / -2.0 %; [600, 1800] by concurrency +1.1 / -0.6 / -0.6 % and -2.6 / -5.1 / -4.4 % (one live pair cannot
rank [600, 1800] against [0, 1800]). Warmup was 1,186 s (traced) and 1,233 s (control), unchanged from the full point's
1,233 s and 35-36 % of a probe's lease. The calibration ratios were applied by division to `window`'s values, not by
`estimate` (the two C=128 calibration points were not in r9-b-traced's read roots; their ratios are r9-b-records'
`windows --point-rows` values).

**Still unproven.**

- 8-GPU calibration transfer: one EP4 and two EP8 full points, one per configuration at C=512 and C=1024, and no
  second DEP8 C=1024 point on either side of the collapsing line (phase 3's regime: TokenSpeed DEP8 C=1024 against
  vLLM 448799): a DEP8 probe has no same-regime calibration yet, so its band is the uncalibrated one.
- Repetition noise per regime: one repeated configuration (C=64; hours differ 4.4-16.5 %); no regime has the 3+
  repetitions that separate an estimator's error from the hour's own noise. Every band is against one hour per point.
- A warmup of 2-9 requests per lane (`--client-warmup-requests`): untested; only N = 1 (fast) and 10 (standard) were
  measured.
- Every band is in-sample over 1-5 points per regime, so it is a floor, not a bound: r5-ep8-full-c1024 given as a
  probe and calibrated by both C=512 EP points (`--calibrate-by regime`; the band leaves its own configuration's
  r5-ep8b out, `estimate` does not) is -4.7 / -5.8 / +2.2 % against its hour, outside the band's -5.2 / -4.8 / +3.5 %
  worst on output. A regime or layout not in the evidence (EP8 at C=256, vLLM DEP8) gets the pooled band, which no
  point of it checked.

**The evidence** (`RECIPE_EVIDENCE`; each point a kept directory named by the SHA-256 of its `SHA256SUMS`, produced by
the listed campaign worker; CONFIG labels for leave one configuration out):

| point | SHA256SUMS SHA-256 | CONFIG | regime | C | GPUs | produced by |
|---|---|---|---|---|---|---|
| a8-c64-k8 | `099f69792dacc03ddd2a7c0019eb9ec1d632a2e7f79ed428101ca9d3d7d22ed8` | ts-base-tp2 | 2gpu-healthy | 64 | 2 | run 20261204T210759Z-1689078c3a round 0008 request a8-c64-k8 |
| r1-m-c64-r1 | `8a7d65d3c5f72ff17435691726fca43122af0a75b4b24cbc9c078ad65e4afef8` | ts-camp-dp2tp2 | 2gpu-healthy | 64 | 2 | run 20261203T035856Z round 0001 worker r1-m-c64 |
| r2-c64-diag-r2 | `9560711c55f8cc2d72348ecc994cdb29216f429fc0a905df2ee40b1d990699e5` | ts-camp-dp2tp2 | 2gpu-healthy | 64 | 2 | run 20261203T143217Z round 0002 worker r2-c64-diag |
| r2-ref-sglang-c64 | `5f6fc389d0eb5a5dad135bbe1300197ba6529f1b1ff90740d14daad93fe0a2a6` | sglang-dp2tp2 | reference | 64 | 2 | run 20261203T143217Z round 0002 worker r2-ref-runs |
| a8-c128-k8 | `6877fadfef8bc16bd67b2a1cd0db8b5932275b2f44c2e9a8e118f8d4320d87a9` | ts-base-dp2tp2 | 2gpu-healthy | 128 | 2 | run 20261204T210759Z-1689078c3a round 0008 request a8-c128-k8 |
| r2-base-c128-r1 | `22cfe726bac7fce717702556e87dcb9e7dc255a178aeef9d4515be70558ad6bc` | ts-camp-dp2tp2 | 2gpu-healthy | 128 | 2 | run 20261203T143217Z round 0002 worker r2-base-c128 |
| r3-vllm-ref-c128 | `21c823262ede469442207b1f471f85b1be0d90805d85ada890a6a58bd04c2bc0` | vllm-dp2 | reference | 128 | 2 | run 20261203T193520Z worker r3-vllm-ref |
| a8-c256-k8 | `9e6678323711c2f0d06af0f980887912247460fedd4579d10bb4faa871003f36` | ts-base-dp2tp2 | 2gpu-queueing | 256 | 2 | run 20261204T210759Z-1689078c3a round 0008 request a8-c256-k8 |
| r2-base-c256-r1 | `d95eb708089269ddab260f6d1c64e983a03eab169a32ebc52cc3bd213c8f59c6` | ts-camp-dp2tp2 | 2gpu-queueing | 256 | 2 | run 20261203T143217Z round 0002 worker r2-base-c256 |
| r2-ref-vllm-c256 | `397f357c4bea27504c8680bc2d155b4447145021605170a6262a63a2f079a826` | vllm-dp2-umbp | reference | 256 | 2 | run 20261203T143217Z round 0002 worker r2-ref-runs |
| r9-c384 | `8e557da36a14e5cf643819fd178035b8b80b101de1f01a5d4e3ca0a997fa4425` | ts-base-dp2tp2 | 2gpu-queueing | 384 | 2 | run 20261205T023300Z-26ac3d391a round 0009 request r9-c384 |
| r2-base-c384-r1 | `91b7492235f63997b9b19f1860def0083e5e9049eb1cff29b52b5952ebf0f2cb` | ts-camp-dp2tp2 | 2gpu-queueing | 384 | 2 | run 20261203T193520Z round 0002 worker r3-base-close |
| r3-vllm-ref-c384 | `37103dc5d09101f20f2a3d4c177054b428dd513da4b830b86a6943881136f15d` | vllm-dp2-umbp | reference | 384 | 2 | run 20261203T213543Z round 0003 worker r4-vllm-close |
| ep4-c512 | `f22ff4f83b28a93b7750979c06dc7616d936ebb0e0043918f53c42c9e5b7def3` | ts-tuned-ep4 | ep-healthy | 512 | 4 | run 20261204T025937Z round 0003 worker r5-ep4 |
| r5-ep8b-dp8ep8-c512-r1 | `03f427c9c0d4388550623699d02e5fc7d4ddb71f0c28d59096b0f6479bc0b9b7` | ts-tuned-ep8 | ep-healthy | 512 | 8 | run 20261204T025937Z round 0003 worker r5-ep8b |
| r5-ep8-full-c1024 | `8f6cf7695428b10a6da5f10e41c4585110c7c50cb67fc3e0b75086e55e8edf11` | ts-tuned-ep8 | ep-healthy | 1024 | 8 | run 20261204T025937Z round 0003 worker r5-ep8 |
| b7-dep8-baseline-c1024 | `9d84984f0b2140420cc8ff14adda0d4c62ddc2b8e50ec47b3c274269dbd23cab` | ts-base-dep8 | 8gpu-collapsing | 1024 | 8 | run 20261204T152655Z-02fc512ae5 round 0007 worker b7-c1024 |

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
  `shared`), plus 5.5 GB a rank for TokenSpeed's retraction-snapshot pool. The two-GPU DP2TP2 configurations
  (attention TP 1, sharded) pin the whole table on each rank: DeepSeek V4.1 Flash 1017's two tables
  (384,006,168 and 384,016,682 rows x 264 B) are 202.76 GB, so 208.26 GB a rank, 416.5 GB for the server. A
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
