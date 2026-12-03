# serving/ — serving an inference engine for a measurement

Serving an inference engine for a measurement, independent of the engine: starting, checking and stopping a server
through a recorded process group, one job of server, clients and GPU admission windows, and the reference engines'
(vLLM, SGLang) recipes and serving configurations. TokenSpeed's own measuring tools are in
[`tokenspeed/serving/`](../tokenspeed/serving/README.md).

The tools here are ports of [lightseekorg/amd-tracking](https://github.com/lightseekorg/amd-tracking) at
`312e8f3099daeebd3105280acee3369d1f104b16`, the owners of these jobs from that commit on. They still use
amd-tracking's GPU admission (`apps/shared/gpu_admission.py`), measurement records, EvalScope matrix and model
configurations: set `AMD_TRACKING_ROOT` to an amd-tracking checkout. amd-tracking's `server-job.sh` (fault
watchdog, lease grace) runs the jobs emitted here unchanged.

| Path | Job |
| --- | --- |
| `manage_server.py` | amd-tracking `skills/inference_engine/benchmark/scripts/manage_server.py` (`start`, `status`, `stop`, `guard`, `run`, `run --config ... --emit-job`, `infx-acceptance`; the `facts` its header names is not in the ported commit): its header lists the port's differences. `run --config --recipe-root DIR` takes the configuration's recipe from `DIR/<model>/`, e.g. `recipes/` here; a reference-engine recipe's record names its engine, so the emitted job needs no `TS_BIN`, the `infx-agentic` clients scrape the engine's own `/metrics` (`AIPERF_REQUIRED_SERVER_METRIC_PREFIX` `<engine>:`) and must name that engine as `framework`. Tests: `test_manage_server.py` (`SERVING_PORT_ORIGINAL_TESTS=1` also runs amd-tracking's own `manage_server` tests with the port in the original's place) |
| `recipes/reference-recipe-common.sh` | The part every reference recipe shares (amd-tracking `apps/inference_engine_benchmark/recipes/reference-recipe-common.sh`): `--print-argv` (argv lines, `env` lines and one JSON record line), and the router (`RECIPE_FRONTEND`) and sidecar (`RECIPE_SERVICE`) layouts InferenceX serves behind `vllm-router` / the SGLang Model Gateway with UMBP KV offload, supervised in the recipe's process group |
| `recipes/deepseek-v4.1-flash/{vllm,sglang}-dspark5-*.sh` | InferenceX's DeepSeek V4.1 Flash MI355X FP4 AgentX recipes (`inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/dsv41flash/{vllm,sglang}/mi355x-fp4-mtp/agentic.yaml` at InferenceX `d490919c996b5169a3e9345ae3c64e32ccfba357`), one file per layout, `RECIPE_CONC` the override block and `RECIPE_SYNTHETIC_ACCEPTANCE` InferenceX's forced acceptance, and two opt-in logging variants for the server-log breakdown (`tokenspeed/serving/e2e_decompose.py --engine`), off by default so the published recipe is unchanged and recorded as the variant's `log_detail` when set: SGLang `RECIPE_DECODE_LOG_INTERVAL=N` (`--decode-log-interval N`; 1 logs every decode round, the exact split) and vLLM `RECIPE_LOG_STATS_INTERVAL=N` (`VLLM_LOG_STATS_INTERVAL=N`, the stats lines' period): `vllm-dspark5-{tp2,tp4}.sh` and `sglang-dspark5-{tp2,tp4}.sh` (amd-tracking's, SGLang TP2 with its C=64 block), `vllm-dspark5-dp2.sh` (TP1 x DP2 behind vllm-router: `override_dp2_c128`, `override_dp2_umbp_c256` and `c384` with the UMBP DRAM KV-offload server) and `sglang-dspark5-dp2tp2.sh` (TP2 + DP2 attention behind the Model Gateway: `override_tp2_c32_dp`, `override_tp2_c64_dp`). Each runs on an image runtime from amd-tracking's `skills/inference_engine/recipe-discovery/scripts/prepare_runtime.py --kind image` (`VLLM_ENV_FILE`, `SGLANG_ENV_FILE`); `vllm-dspark5-dp2.sh` also needs `VLLM_ROUTER_PATH` (`pip install --target DIR vllm-router==0.1.14`). Tests: `test_reference_recipes.py` (every concurrency's argv and record, the logging variants off and on, and the supervisor with a stand-in engine) |
| `config/deepseek-v4.1-flash/agentic-*.json` | Serving configurations of InferenceX's published points served with those recipes: `agentic-vllm-dp2-umbp-c256.json` (448419), `agentic-sglang-dp2tp2-c64.json` (448180); clients `smoke`, a 600 s AgentX smoke and the 3600 s InferenceX-length run (`--client` picks) |

A reference-engine job, emitted and run under the host's GPU lease:

```bash
AMD_TRACKING_ROOT=$AMDT python3 serving/manage_server.py run --config serving/config/deepseek-v4.1-flash/agentic-vllm-dp2-umbp-c256.json \
  --recipe-root serving/recipes --model-path $MODEL --tokenspeed-source $TS --inferencex $INFX --env-file $ENV_FILE \
  --run-dir $OUT/job --emit-job $OUT/job.job --server-port 32300 --client smoke --client smoke-agentic-c256
GPU_LEASE_COUNT=2 <locked-job.sh> $OUT/rec $AMDT/skills/inference_engine/benchmark/scripts/server-job.sh $OUT/job.job $OUT/job
```
