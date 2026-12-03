# serving/ — serving an inference engine for a measurement

Serving an inference engine for a measurement, independent of the engine: the reference engines' (vLLM, SGLang)
recipes. TokenSpeed's own measuring tools are in [`tokenspeed/serving/`](../tokenspeed/serving/README.md).

The recipes here are ports of [lightseekorg/amd-tracking](https://github.com/lightseekorg/amd-tracking) at
`312e8f3099daeebd3105280acee3369d1f104b16`, the owners of these jobs from that commit on.

| Path | Job |
| --- | --- |
| `recipes/reference-recipe-common.sh` | The part every reference recipe shares (amd-tracking `apps/inference_engine_benchmark/recipes/reference-recipe-common.sh`): `--print-argv` (argv lines, `env` lines and one JSON record line), and the router (`RECIPE_FRONTEND`) and sidecar (`RECIPE_SERVICE`) layouts InferenceX serves behind `vllm-router` / the SGLang Model Gateway with UMBP KV offload, supervised in the recipe's process group |
| `recipes/deepseek-v4.1-flash/{vllm,sglang}-dspark5-*.sh` | InferenceX's DeepSeek V4.1 Flash MI355X FP4 AgentX recipes (`inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/dsv41flash/{vllm,sglang}/mi355x-fp4-mtp/agentic.yaml` at InferenceX `d490919c996b5169a3e9345ae3c64e32ccfba357`), one file per layout, `RECIPE_CONC` the override block and `RECIPE_SYNTHETIC_ACCEPTANCE` InferenceX's forced acceptance: `vllm-dspark5-{tp2,tp4}.sh` and `sglang-dspark5-{tp2,tp4}.sh` (amd-tracking's, SGLang TP2 with its C=64 block), `vllm-dspark5-dp2.sh` (TP1 x DP2 behind vllm-router: `override_dp2_c128`, `override_dp2_umbp_c256` and `c384` with the UMBP DRAM KV-offload server) and `sglang-dspark5-dp2tp2.sh` (TP2 + DP2 attention behind the Model Gateway: `override_tp2_c32_dp`, `override_tp2_c64_dp`). Each runs on an image runtime from amd-tracking's `skills/inference_engine/recipe-discovery/scripts/prepare_runtime.py --kind image` (`VLLM_ENV_FILE`, `SGLANG_ENV_FILE`); `vllm-dspark5-dp2.sh` also needs `VLLM_ROUTER_PATH` (`pip install --target DIR vllm-router==0.1.14`). Tests: `test_reference_recipes.py` (every concurrency's argv and record, and the supervisor with a stand-in engine) |
