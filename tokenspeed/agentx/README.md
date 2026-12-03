# AgentX results

Tools over InferenceX AgentX results (the `agentic-c<N>.json` that `python3 -m infx.bench agentic` writes), for comparing TokenSpeed with other engines on InferenceX's chart.

| Tool | What it does |
| --- | --- |
| `agentx_frontier.py` | Throughput per GPU against P90 interactivity: one Pareto line per series (`--point SERIES=RESULT.json`, globs allowed, e.g. `tokenspeed`, `vllm`, `tokenspeed ep8` for a feature), the dashboard's published frontier dashed with hollow markers (`--published` a `reference_table.py` `table.json`), labels `c<conc> <layout>`, linear throughput axis (`--y-max`, `--y-step`; `--y-scale log`), published frontiers dashed, the style of lightseekorg/amd-tracking#40's figure. `--style dashboard` draws the InferenceX dashboard's Optimal Only view (one smooth curve per engine through its frontier, one `MI355X (<engine>)` tag each, no per-point labels; `--split-dates ENGINE` gives that engine one curve per publication date, the newest in its own colour; `--point-labels` names every point by layout and concurrency, e.g. `DEP8 C=1024`; labels and tags are placed where they overlap nothing); `--x e2e_norm_intvty` for the end-to-end-normalized axis; `--min-conc`/`--max-conc`; `--csv` writes every point's throughput, interactivity, TTFT and ITL (needs no matplotlib). Test: `test_agentx_frontier.py` |
