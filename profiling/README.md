# profiling/ — ROCm capture and trace reduction

Capturing hardware traces with `rocprofv3` and reducing them to something readable.
Capture configuration and the reducers that consume it live together so the two cannot
drift apart.

```
profiling/
├── README.md             # this file
├── prof.sh               # rocprofv3 wrapper: `trace` (kernel trace; also a server launcher stand-in) and `att` (ATT capture)
├── att.json              # default ATT config — 1.5 GiB buffer (0x60000000)
├── att-probe.json        # small-buffer ATT config — 256 MiB (0x10000000)
├── att_analyze.py        # reduce an ATT stats CSV to per-category latency/stall/idle
├── test_att_analyze.py   # non-GPU unit tests for the reducer (pytest)
├── test_prof_att.py      # prof.sh att: env overrides reach the effective config, undecoded dispatches fail it, PROF_WRAP_MODE (rocprofv3 stubbed; pytest)
├── test_prof_rocm.py     # prof.sh resolve_rocm_dir: /opt/rocm-*, $ROCM_PATH of an unpacked runtime, venv layout, in that order (pytest)
├── analyze_trace.py      # per-step GPU time from PyTorch-profiler Chrome traces or rocprofv3 CSV
├── test_analyze_trace.py # non-GPU unit tests for its anchor step split and per-kernel detail (pytest)
├── graph_event_smoke.py  # does a timing event recorded in CUDA-graph capture become a timed node?
├── test_graph_event_smoke.py  # non-GPU unit tests for its second-replay verdict (pytest)
├── dist_timing.py        # per-call event timing of a call every torch.distributed rank makes together (or one kernel alone)
├── test_dist_timing.py   # non-GPU unit tests for its statistics and argument helpers (pytest)
├── stack_sample.py       # py-spy stack samples of running processes (by process group), runs of identical stacks, shares per activity
├── test_stack_sample.py  # CPU tests: run summary, classify, attach-failure report, a live dump of a child process (pytest)
├── numa_placement.py     # host NUMA placement, live: each GPU's PCI numa_node and local_cpulist, numa_balancing; per process its CPU affinity, pages per node and threads; host-sample/host-window: gpu-job.sh's host CPU load and thread placement record and its reader
├── test_numa_placement.py # CPU tests on a recorded sysfs/proc tree, fixtures/numa/ (pytest)
├── hip_flag_defaults.py  # a HIP runtime flag's compiled-in default (HIP_FORCE_DEV_KERNARG, ...) read from libamdhip64's CLR flag table, no GPU
├── test_hip_flag_defaults.py # its tests on a small library built with the host's C compiler (unittest, pytest runs it)
├── soak-rocprof.sh       # tokenspeed/tests-job.sh's TESTS_JOB_WRAP: a test run under prof.sh trace in collection windows
├── test_soak_rocprof.py  # its tests: prof.sh and rocprofv3 stand-ins (unittest)
├── gpu_activity.py       # per-GPU activity of stated time windows from amd-tracking admission samples; gpu-sample/gpu-window: gpu-job.sh's GPU power, clock and temperature record (hwmon sysfs) and its reader
├── test_gpu_activity_metrics.py # CPU tests of gpu-sample/gpu-window on a fake sysfs tree (pytest)
└── test_gpu_activity.py  # CPU tests: window activity, unobserved GPUs not called idle, cache writes, KFD eviction and device VRAM per window, eviction classes and stalls, VRAM-full onset and drops, host memory counters, `--own-kfd all`, `--own-kfd placement` on an ATOM DEP8 window, the `auto` default and the eviction refusal, `--power-csv` alone (pytest)
```

## Files

- `analyze_trace.py --categories MAP.json --out DIR TRACE...` — splits a decode loop into steps
  (by graph launches, or by GPU idle gaps) and attributes each step's kernel time to categories
  given by an ordered regex map (a project supplies its own map, for example
  `tokenspeed/step-timing/categories.json`). Stdlib only. PyTorch's profiler (TokenSpeed's
  `/start_profile`) recorded no GPU kernels for TokenSpeed on ROCm 7 / PyTorch 2.14 (kineto thread
  error) nor on ROCm 10.2 / PyTorch 2.15 (cpu_op only, even with `HSA_TOOLS_DISABLE_REGISTER=0`);
  `rocprofv3` kernel tracing deadlocked multi-GPU servers on ROCm 7 but not on ROCm 10.2, where a
  TokenSpeed TP4 server started under `prof.sh trace` with `PROF_TRACE_OUT` (below) traced all four
  ranks. Check both before relying on a trace.
  A TRACE ending in `.csv` or `.csv.gz` is a rocprofv3 CSV, a gzipped one (the `<pid>_kernel_trace.csv.gz` a
  campaign keeps) read in place with the same output as its unpacked form; any other TRACE is a Chrome trace.
  `--step-mode anchor --anchor REGEX` starts a step at every kernel matching REGEX (a rocprofv3 trace
  has no graph-launch events), `--window START:END` keeps the kernels that start START..END s after
  the rank's first kernel and `--segment K [--segment-gap 0.5]` the K-th stretch of GPU activity between
  idle periods (one client phase of a whole-server trace, `-1` the last), `--anchor-run K [--anchor-run-gap 30]
  [--anchor-run-min 3]` the K-th run of anchors less than the gap (ms) apart (one request's decode when
  the GPU never idles between requests; the runs are listed on stderr); `--detail [--detail-step I] [--layer-anchor REGEX]` writes
  `step_kernels.csv` (every kernel of one step in GPU order with its duration, the idle gap before
  it and its category) and `layers.csv` (the step cut at every `--layer-anchor` kernel: kernels,
  busy and idle time and per-category time per segment), and the step's wall, kernel-busy time and
  idle fraction in `report.md`. From a rocprofv3 CSV, `step_kernels.csv` also carries each kernel's
  launch geometry and resources (`grid_wg` = workgroups, the product over x/y/z of ceil(grid work-items /
  workgroup size); `wg_size`, `vgpr`, `accum_vgpr`, `sgpr`, `lds_static_bytes`, `scratch_bytes`, and `lds_bytes`), and
  LDS (`LDS_RULE`): rocprofv3's `LDS_Block_Size` is the kernel descriptor's static group segment
  (`.group_segment_fixed_size`), so a Triton or Gluon kernel, whose LDS is all dynamic (given at launch), reads 0
  there (TokenSpeed's `gluon_dsv41_selected_attention_gfx950`: 0 traced, 100,352 B in its Triton metadata);
  the traced column is `lds_static_bytes`, and `lds_bytes` (static + dynamic a workgroup) is filled only from
  `--kernel-lds PATH` (a JSON object `{symbol: bytes}` or a Triton cache directory: each `<hash>/<name>.json`'s
  `shared` plus its `.amdgcn`'s static size; a symbol cached with two sizes is left empty), never a guessed 0.
  `--symbol-geometry` writes `symbol_geometry.csv`: per kernel symbol, its launches and min/median/max
  workgroups inside the analysed steps and before the first step (a phase's prefill), to compare a
  kernel's decode grid with its prefill grid. `--geometry-durations REGEX` writes `geometry_durations.csv`: per
  kernel symbol matching REGEX and workgroup count, its launches inside the analysed steps and their duration
  (mean, p10, p50, p90 us), to see how a kernel's time follows its grid (an attention launched one workgroup a
  query row against its rows); with `--geometry-bins NAME=LO-HI,...` also `geometry_bins.csv`: per symbol and
  named bin of workgroup counts (inclusive), every rank's launches pooled (launches, workgroups mean, duration
  mean, p10, p50, p90), e.g. a one-workgroup-a-row top-k's in-pass time near a bench's row count.
  `--geometry-by-size` keys those launches by workgroup size too (a `workgroup_size` column in both files;
  `GEOMETRY_BY_SIZE_RULE`): one symbol at one grid with two block sizes (4 and 8 warps) gives a row each.
  `--geometry-context REGEX` keys them by the workgroups of the latest earlier launch (GPU start order, same rank) of a
  symbol matching REGEX (a `context_workgroups` column, empty before the first; `GEOMETRY_CONTEXT_RULE`): a kernel
  that loops over row blocks in one program, whose grid does not follow its rows, told apart by a sibling's grid.
  `--geometry-rank-ratio N` (with `--geometry-durations`) writes `geometry_rank_ratio.csv` and a report section: per
  launch shape every rank launched at least N times, each rank's p50 over the ranks' median p50, and per rank the
  time-weighted mean ratio and its excess in us a rank-step (the `all` rows' `excess_us_per_step`; launches a
  rank-step count the steps the launches were gathered over; `GEOMETRY_RANK_RATIO_RULE`), the report's shape table
  the `GEOMETRY_RANK_RATIO_TABLE_ROWS` (40) largest by time share: a GPU slower at equal work (the same kernel at
  the same shape) told from one that carries more.
  `--launch-runs SYMBOL_REGEX=JOIN_REGEX [--launch-runs-mark REGEX]` writes `launch_runs.csv`: per step (only steps
  holding a `--launch-runs-mark` kernel, e.g. prefill-carrying ones), the runs of launches of one symbol with the same
  Y and Z workgroups and only `JOIN_REGEX` kernels between them, pooled by symbol, Y, Z and the run's summed X
  workgroups (runs, launches, total and per-run us, runs a step): one call that tiles its rows over launches read back
  as the call's shape (the gfx950 DeepSeek V4.1 indexer's qtile scorer: X a tile's rows / 4, Y its keys / 256).
  `--kernel-stats` writes `kernel_stats.csv`: per kernel symbol over
  every rank's analysed steps, its dispatches (and per rank-step), total time, per-dispatch duration
  distribution (mean, p10, p50, p90, max) and launch geometry (workgroups min/median/max, workgroup size,
  VGPRs, LDS; `grid_wg_total` the workgroups of every dispatch with a geometry and `ns_per_wg` their time per
  workgroup, e.g. ns per query token of a kernel launching one workgroup a token), sorted by total time: two
  engines' kernels side by side. With it, `--stats-context REGEX` splits the row of every symbol matching REGEX
  by the kernels before and after it on the same hardware queue in the step (`SYMBOL | prev=PREV | next=NEXT`,
  `-` at the queue's first or last kernel of the step), so one symbol that serves several tensors (an in-place
  RoPE before the attention, before the indexer, after the output) gets a row per call site, and
  `--stats-step-mark REGEX` splits every row by whether its step holds a kernel matching REGEX (` | step=marked` /
  ` | step=unmarked`, e.g. prefill-carrying against decode-only steps), each row's `dispatches_per_rank_step`
  then counting only the rank-steps of its kind; a split row's
  `lds_bytes` is its symbol's. `--queue-stats` writes `queue_stats.csv`
  (per rank, hardware queue and category over the analysed steps: dispatches and total us; the queue is rocprofv3's
  `Queue_Id`, a Chrome trace's kernel `args.stream`) and a report section with each rank's queue count and, per
  category, the queues its dispatches ran on (e.g. whether a HIP graph's replays used one hardware queue or
  several). `--step-excess REGEX` (with `--step-excess-max-ms MS`) writes `step_excess.csv` and a report section:
  per rank, the steps holding a kernel matching REGEX against the median of the other steps, their summed wall,
  busy, idle and per-category excess (`STEP_EXCESS_RULE`; e.g. a live rebalance's chunk rounds split into the RCCL
  transfer, the copies and the idle GPU). `--pass-busy` (with `--pass-kind KIND=REGEX`, `--pass-kind-absent`, `--pass-kind-default`, joint typing
  over the DP ranks by `--pass-kind-joint-us` / `--pass-kind-joint-as`, `--pass-collective REGEX`, `--gap-classes`)
  writes `pass_busy.csv`, `pass_gaps.csv` and `pass_top_gaps.csv` (`PASS_BUSY_RULE`): per rank and kind of pass the
  wall (to the next pass's first kernel), GPU span, busy union, idle inside the span and before the next pass, idle
  by gap size, exchange time, and the launch mode from rocprofv3's `Correlation_Id` (dispatches of one host call share
  it: a graph replay's segments; one ID a dispatch: kernel by kernel), with each idle gap booked to what ends it;
  `--pass-segments` (r3-dk) adds `pass_segments.csv`, every graph segment start keyed by the dispatch issued just
  before it and its queue and the segment's first dispatch and its queue, with starts and idle ms a pass (what sets a
  replay's segment count), and `--segment-group NAME=REGEX` (repeatable, first match on `PREVIOUS>FIRST`) groups them
  into `pass_segment_groups.csv`;
  `--trace-windows all|0-23,...` splits steps inside rocprofv3 collection windows (a step's wall runs to the next
  step of its window) and `--anchor-merge-us` keeps one step a preparation that matches `--anchor` twice (test
  `test_pass_busy_per_kind_launch_mode_and_gaps`). `--detail-steps all|match:REGEX|I,J,...` writes one
  `detail/step_kernels-<rank>-<step>.csv` (the `--detail` columns) per selected step with `detail/index.csv`
  (wall, kernels, start), e.g. every step that holds an extend forward (`match:^compute_position_kernel$`) for
  `kernel_components.py --parts` per step; `--detail-grid REGEX` adds the largest workgroup count of the step's
  kernels matching REGEX (`grid_match`: a kernel launched one workgroup per token gives the extend's tokens);
  `--clock-offset S` (UNIX time minus the traced host's `CLOCK_BOOTTIME`, the rocprofv3 timestamp clock) adds each
  step's `start_utc` to `steps.csv` and the index, which `tokenspeed/serving/batch_log.py trace-steps` joins with
  the server log's batch lines. Tested without a GPU in `test_analyze_trace.py`.
  For a per-kernel-symbol summary without steps, amd-tracking has
  `skills/inference_engine/kernel-profile/scripts/summarize_trace.py`.
- `graph_event_smoke.py OUT.json` — on one idle GPU, checks that `torch.cuda.Event(enable_timing=True,
  external=True)` recorded during stream capture becomes a timed event-record node, on the
  capture stream and on a forked stream, and measures the per-node overhead. Run it before
  instrumenting a captured graph with timing events. The second-replay check fails when an event is
  not refreshed by a replay (stale: outside replay 2) or moves inside the graph by 0.5 ms or more
  relative to the graph's first event; a shift of the host launch gap before the graph
  (`launch_gap_ms`, `max_offset_shift_ms`) is reported, not failed. Its verdict logic
  (`replay_checks`) is tested without a GPU in `test_graph_event_smoke.py`.
- `dist_timing.py` — importable core for timing one collective call (a layer with a token
  exchange, a collective) on every rank of a `torchrun` job, eager or as CUDA-graph replay (pass
  `graph.replay`): `time_calls` puts timing events around each call after a device sync and a
  barrier; `reduce_repetition` takes the per-rank median and, per call, the max over ranks (the
  step waits for the slowest rank); `aggregate` gives median/min/max over repetitions;
  `time_calls(..., before=l2_flush())` flushes L2 before every timed call outside its events, `graph_capture`
  captures a call as a graph to time `graph.replay`, and `samples_us` gives p50 (the sample at rank n // 2),
  min, max and every sample in us: one kernel alone on one GPU (no barrier), as the `vllm/amd-kernels/` benches do.
  `first_call` reports the host time of the first call and the files it added to
  `TRITON_CACHE_DIR` (a JIT compile, to be excluded by warmup); `gpu_context` records
  `HIP_VISIBLE_DEVICES`, the matching amd-smi indices and the GPU processes there, through
  `board/gpu-wait.py`; `appeared` lists the PIDs (host PIDs) that showed up between two snapshots. Run alone it prints `gpu_context()`. Project wrappers supply the call and
  its correctness check, for example `tokenspeed/petit-layer/petit_layer.py`. `dist_timing.py copy --rows R,... --row-shape 64,512 [--extra-rows N] [--mode eager|graph|both]` times one device-to-device tensor copy alone (one GPU, under the lease): `dst[:R].copy_(src)`, PyTorch's same-dtype contiguous copy (one hipMemcpyAsync, the `__amd_rocclr_copyBuffer` blit kernel), L2 flushed before each call, a JSON line per R and mode with the bytes, the repetitions' median call, us per 1k rows and GB/s read plus written: the time a removed copy of R rows gives back.
- `gpu_activity.py --power-csv SAMPLES_CSV --window LABEL=START_UTC,END_UTC --out-json OUT` — an InferenceX job's GPU power
  samples (srt-slurm's `LOGS/power/samples.csv`, about one row per GPU a second) per window: power W mean / p50 / p90 /
  p99 / max, temperature and utilization, per GPU and pooled (`POWER_CSV_RULE`); `--power-csv` beside `--samples` adds
  the same block to each window. Its columns, by the job's `LOGS/power/manifest.json`: `power_w` the device metrics
  exporter's `gpu_power_usage`, `temperature_c` its `gpu_junction_temperature`, `gpu_util_pct` its `gpu_gfx_activity`;
  no clock. The published side of a power comparison: `gpu-window` (below) reads a local `gpu-metrics.jsonl` with the
  same window semantics, so the same profiling window compares power, junction temperature and busy one to one (the
  clocks are local only).
- `gpu_activity.py --samples SAMPLES_JSONL --window LABEL=START_UTC,END_UTC [--margin S] [--cache-listing
  LISTING] [--vram-timeline [GIB]] --out-json OUT` — what the GPUs did in a stated window, from amd-tracking `gpu_admission.py`
  admission samples: per GPU device busy and, for the measured process's own KFD processes, `cu_occupancy`,
  queues, SDMA time and KFD queue eviction time (`evicted_ms_delta`, the growth of the own processes'
  `evicted_ms` counters, and `evicted_samples`, the sample intervals it grew in), each GPU busy, idle or
  unobserved (samples may be gzip-compressed, `*.gz`, as `keep_point.sh` keeps them; the own KFD processes are by default,
  `--own-kfd auto`, `--own-kfd placement`'s per samples file with a `window.json` beside it and `--own-kfd all`'s per
  file without one (`own_kfd_auto` names which; the earlier default `--own-kfd drm-vram` found no rank of a
  TokenSpeed DEP8 server, every GPU "unobserved"), with `--own-kfd drm-vram` those
  within 5 % of an own process's DRM VRAM, or with `--own-kfd all` every sampled KFD process, for an admissible
  placement window of a server that maps peer GPUs' memory, such as an Iris heap, whose DRM VRAM exceeds the device
  and matches none, or with `--own-kfd placement` the ranks `serving/gpu_admission.py`'s placement attribution finds
  in each samples file's window (its `window.json` beside it), its satellites, such as ATOM DEP8's API servers and
  Mooncake clients, listed apart as `own_kfd_satellites`, so the eviction time is the ranks'; with `--eviction-timeline` a window none of whose samples
  holds an own KFD process gets `evictions: {refused: ...}` and a REFUSED line instead of zeros); with `--cache-listing`
  (a Triton cache file listing) the cache files written in each window grouped per kernel, to tell a JIT
  compile from a hang; with `--vram-timeline` each GPU's device VRAM in use (`memory.vram_used`, DRM
  `mem_info_vram_used`: first, min, max and its time, last) and the samples where any GPU's value moved by
  at least GIB GiB (default 0.1), to show a climb to the device total before an out-of-memory abort (which
  process holds it is `serving/gpu_admission.py memory`'s job). `--eviction-timeline [BIN_S] [--vram-full-gib GIB]
  [--co-evict-gpus N] [--stalls LINE_GAPS_JSON [--stall-lead S]] [--log-pressure LABEL=PRESSURE_JSON]` explains
  the KFD queue evictions of each window: the sample intervals where an own process's `evicted_ms` grew, joined
  into episodes and classed per GPU `vram-full` (that GPU's device VRAM at the full mark, default 0.5 GiB under
  the largest sampled: TTM moving buffers out of a full VRAM), `co-evicted` (N or more GPUs at once, default 4: a
  host-side cause such as invalidated registered host memory) or `single`; per GPU the seconds by class, the first
  sample at the full mark (`first_full_utc`, `first_full_s`) and the VRAM falls of at least 5 GiB between samples
  (`vram_drops`, `vram_drop_gib`: a caching allocator's cache released), the episodes by GPU set, bins of BIN_S s
  (evicted s, VRAM max, samples at full, GTT max, and with `--log-pressure`
  the `tokenspeed/serving/batch_log.py pressure --json` running/queue medians, KV share and decode-line share of
  the same bins) and, with `tokenspeed/serving/batch_log.py line-gaps --out-json` stalls, per stall the evicted
  ms inside it and in its lead, and per GPU the evicted ms inside stalls, in leads and elsewhere. `--host-mem
  HOSTMEM` (repeatable, with `--eviction-timeline`; `=== <UTC>` blocks of `/proc/meminfo`, `node*/meminfo` and
  `/proc/vmstat` lines, or `board/gpu-job.sh`'s `lease-status-during.txt`, whose `gpu-lease status` lines are
  skipped) adds to each episode (with the `--host-lead S` seconds before it, default 10) and each bin the host
  counters' increases (compaction, THP, migration, reclaim, NUMA) and the minimum free memory per node, and to the
  summary each counter's rate in the episodes against elsewhere: whether the evictions follow host memory management.
- `gpu_activity.py gpu-window RECORD --window LABEL=START_UTC,END_UTC [--window ...] [--json OUT]` — reads the
  `gpu-metrics.jsonl` that `board/gpu-job.sh` writes with `GPU_JOB_GPU_METRICS_EVERY_S=N` (its sampler is
  `gpu_activity.py gpu-sample --out F --every N (--root-pid PID | --duration S) [--gpus LIST] [--sys-root DIR]`,
  started by gpu-job.sh; `GPU_METRICS_RULE`: per GPU by HIP ordinal and PCI bus, from the amdgpu hwmon sysfs alone,
  `power1_input`, `freq<n>_input` by label (sclk, mclk), `temp<n>_input` by label (junction, mem) and
  `gpu_busy_percent`, each sample's own read time, and a header per lease with the power cap, performance level,
  `pp_dpm_sclk`/`pp_dpm_mclk` levels, partitions, VBIOS and firmware versions; it never opens `/dev/kfd` or runs
  amd-smi, so it is never a GPU process). RECORD is the file (gzipped or not), a record directory or a kept point
  (`keep_point.sh` keeps it as `lease/gpu-metrics.jsonl.gz`). Per window, untrimmed (`GPU_WINDOW_RULE`, the window
  semantics of srt-slurm's `power/samples.csv` as `--power-csv` reads it), per GPU and pooled: power W mean / p50 / p90 / p99 / max, sclk and
  mclk MHz mean / min / p1, each temperature's mean / max, busy mean and share, the sample interval and read time,
  and the headers' device settings.
- `stack_sample.py run --pgid PGID [--pid PID] [--comm-regex RE] --interval S (--duration S | --stop-file F)
  [--native | --nonblocking] --out STACKS.jsonl` — where a running program's host side is: every interval
  it runs `py-spy dump --json` on every process of the process groups (rescanned each sample, so ranks that
  start later are included) in parallel and writes one JSONL record per process per sample (frames
  innermost first, rc and py-spy's error; an attach refusal is named as ptrace and the run exits 2 when no
  dump succeeded). `stack_sample.py summary STACKS.jsonl --frames N --min-run-s S [--thread-regex RE]
  [--out-json]` groups each process's and thread's samples into runs of identical top N frames with start,
  end and duration, so a long stall in one place is one long run. `stack_sample.py classify STACKS.jsonl
  --class NAME=REGEX [--class ...] [--split-class NAME --subclass NAME=REGEX ...] [--thread-regex RE]
  [--since UTC] [--until UTC] [--top N] [--out-json]` gives the share of a thread's samples in each
  activity: each kept thread sample goes to the first `--class` whose regex matches its frames joined by
  spaces (`other` if none, `no Python frame` for an empty stack, i.e. waiting in native code), and the
  `--split-class` samples are split again by `--subclass` with their innermost functions counted
  (`--thread-regex` matches the thread name only; failed dumps are counted and skipped). Blocking dumps pause the target for a few
  ms each; use it beside diagnostic runs, not inside a measurement whose timing is reported. A server
  started by amd-tracking `manage_server.py` records its process group as `process_group` in `server.json`
  (the admission samples' `own` processes carry the same `pgid`). py-spy is `$PY_SPY`, else the one on
  `PATH` (`--py-spy` overrides both); attaching needs CAP_SYS_PTRACE, or root with
  `kernel.yama.ptrace_scope` at most 1.
- `numa_placement.py gpus [--json]` and `numa_placement.py procs (--pgid PGID | --pid PID | --cmdline-regex RE)...
  [--json]` — where a GPU job sits on the host's NUMA nodes, read live (`--sys-root`, `--proc-root` read another
  tree). `gpus`: per GPU in HIP ordinal order (`serving/gpu_admission.py` `gpu_id_map`, the one ordinal mapping),
  its KFD node, gpu_id and PCI address (the KFD node's `domain` and `location_id`), its DRM card and that PCI
  device's `numa_node` and `local_cpulist` (flagged when the list is not its node's `cpulist`), every host node's
  `cpulist`, `kernel.numa_balancing`, `vm.zone_reclaim_mode` and the caller's `HIP_VISIBLE_DEVICES`; run it inside
  the job's lease. `procs`: per selected process (the members of `--pgid`, `--pid`, filtered by `--cmdline-regex`
  over cmdline and comm, or the regex alone over every process) its main thread's `Cpus_allowed_list` and the
  node holding it (`cpu_node`), its pages per node summed from `/proc/PID/numa_maps` (and bytes by each mapping's
  `kernelpagesize_kB`), the share on `cpu_node`, and its threads grouped by `Cpus_allowed_list` with their names;
  exit 1 when nothing matches. For a TokenSpeed server's ranks, `--cmdline-regex 'tokenspeed::scheduler'` or the
  `--pgid` of its `server.json` `process_group`, while it serves. `serving/manage_server.py`'s host-memory record
  (`gpu_numa_nodes`, each node's meminfo) is taken before the start and judges memory; this reads where the
  running processes' CPUs and pages are.
- `numa_placement.py host-window RECORD_DIR --window START_UTC END_UTC [--rank-regex RE | --rank-pid N=PID... | --vllm-anchors LOG] [--rank-parents] [--gpu-map GPUS_JSON] [--threads N] [--smt-offset N [--smt-busy 0.5]] [--json]`
  (`--smt-offset N`, `SMT_RULE`: how often the job's busy threads last ran on a physical core shared with another
  busy job thread, CPUs c and c + N being one core's SMT threads; a host without SMT cannot do it)
  — reads the `host-cpu.jsonl` that `board/gpu-job.sh` writes with `GPU_JOB_HOST_CPU_EVERY_S=N` (its sampler is
  `numa_placement.py host-sample`, started by gpu-job.sh, not by hand), in either format: format 2
  (`FORMAT_RULE`: each process's full argv, each job thread's name and each affinity list written once in a table
  line, a sample naming processes by pid and listing only the job threads that ran or moved) or format 1 (toolkit
  `6034db88` through `fdd727b7`, every process's command cut at 120 characters and every job thread in every
  sample). A record of a lease queued again with the same record dir (`board/leased-job.sh`) holds one header per
  lease (`HEADERS_RULE`): a window takes the GPUs and visible devices of its own lease's header and pairs no two
  samples of different leases. The job is `JOB_RULE`'s: the command's tree, every process whose environment holds
  the job's `GPU_JOB_HOST_CPU_JOB` token (a process that detached and was reparented, such as `gpu_admission.py window
  start`'s sampler, and gpu-job.sh's lease poller), every process once booked to the job, and their descendants; a
  format 1 record counted only the command's tree, so the admission sampler is among its other processes. Over the
  samples in the window: cores busy (mean, p90, max of the per-sample values) for the host (`/proc/stat`), the job,
  the other processes (host minus the job and the sampler: other tenants' processes outside this PID namespace
  included) and the other processes visible here; the top other consumers by user and command (with their pids in
  `--json`, whose full argv a format 2 record's proc lines hold); per server rank (a job process whose comm or
  cmdline matches `--rank-regex`, default `(?i)_dp(\d+)`: TokenSpeed's `scheduler_dp<N>_tp0`, vLLM's
  `EngineCore_DP<N>`; rank N drives the job's N-th visible GPU) its GPU and that GPU's NUMA node (the `gpus` rows the
  sampler recorded at start, or `--gpu-map`), busy thread seconds by node (a thread's CPU time in a sample booked to
  the node of the CPU it last ran on), the share on the GPU's node, the CPUs it ran on, its affinity lists and its
  threads' moves between nodes; the same per GPU. Exit 1 when the window holds no sample. `--rank-pid N=PID`
  (repeatable) or `--vllm-anchors SERVER_LOG` (each `vllm-step-anchor` line's `pid` as its `dp`, from a vLLM served
  with `RECIPE_STEP_RECORD=on`: the worker driving that GPU) name the rank processes by ID in place of the regex
  (`RANK_PID_RULE`), and `--rank-parents` adds each one's parent (vLLM's `EngineCore_DP<N>`): a sampler before this
  change recorded a process's command line once, at first sight, so vLLM's ranks, which rename themselves after
  spawning, kept their spawn line and match no regex. The sampler now reads a process's command line again when
  its comm changes.
  `--threads N` adds the job's threads by CPU seconds over the window (`THREADS_RULE`): the top N threads with their process and thread name, and the top N (process, thread name) pairs summed over their threads with the busiest one's cores, so a serial stage (one thread near 1.0 core, e.g. a Mooncake TCP transport's one `mc-tcp-io-0` I/O thread a rank) shows apart from its process (test `test_host_window_threads`).
- `hip_flag_defaults.py LIB FLAG [FLAG...] [--json]` — the default a HIP runtime starts from for an environment
  flag that is unset (for example `HIP_FORCE_DEV_KERNARG`, `GPU_MAX_HW_QUEUES`), read from the `libamdhip64` shared
  library itself: ROCm's CLR (`rocclr/utils/flags.hpp`, `flags.cpp`) defines each flag as a global initialized to
  its default and lists it in a table of `{name, &variable, type, isDefault}` entries, whose two pointers are
  `R_X86_64_RELATIVE` relocations in a position-independent library. The tool reads the ELF's section headers and
  `.rela.dyn` (never loads or runs the library, no GPU), finds the table entry whose name pointer is the FLAG string,
  and prints the entry's type code (1 = bool in ROCm 7.x's table), the variable's initial bytes and section (a
  `.bss` variable is zero) and the default as a bool and a 32-bit integer, with the library's SHA-256; `--json` one
  object. Exit status 1 when a flag is absent from the table. Device settings may still act on the starting value;
  the runtime's own `AMD_LOG_LEVEL=3` log shows what it chose. Standard library only; a little-endian ELF64 x86-64
  library. It answers which launch settings two engines' runtimes run with, beside `numa_placement.py`'s host
  placement. Tests:
  `test_hip_flag_defaults.py` (a small library with CLR's table layout, built with the host's `cc`; skipped without
  one), including a run of the tool copied out of the checkout.

  ```bash
  python3 profiling/hip_flag_defaults.py "$(python3 -c 'import torch, os; print(os.path.join(os.path.dirname(torch.__file__), "lib", "libamdhip64.so"))')" HIP_FORCE_DEV_KERNARG GPU_MAX_HW_QUEUES
  ```
- `prof.sh trace <cmd>` — kernel trace, printed as per-kernel runtime, block size, register
  and scratch usage.
- `PROF_TRACE_OUT=DIR prof.sh trace <cmd>` keeps one `DIR/<pid>_kernel_trace.csv` per traced process
  (each rank of a multi-process server, with its GPU `Agent_Id`; `<pid>_agent_info.csv` maps agents)
  instead of printing the summary; `PROF_TRACE_EXTRA` adds rocprofv3 options. The CSVs are written when
  the processes exit, also on the SIGTERM a server stop sends (rocprofv3's signal finalization).
  Trace a busy server in windows: a whole-run kernel trace of a serving run is tens of GB of CSV.
  rocprofv3's `--collection-period` (`-P START_DELAY:COLLECTION_TIME:REPEAT`, seconds by default) sets
  the windows. With rocprofv3 1.4.2, a repeat of 0 (documented as "repeat indefinitely", e.g.
  `-P 200:6:0`) recorded a single window. To get several windows, give one triplet per window with
  repeat 1, e.g. `PROF_TRACE_EXTRA='-P 240:10:1 50:10:1 50:10:1'`; `prof.sh windows '240:10:1 50:10:2' [SCALE]` prints that value from a spec with repeats (SCALE 1000 for `--collection-period-unit msec`). Check where the windows fell by the
  kernel timestamps in the CSV rather than computing it from the delays.
  `PROF_WRAP_BIN=<launcher>` makes `prof.sh ARGS...` mean `prof.sh trace <launcher> ARGS...`, so
  `prof.sh` can stand in for a launcher that a recipe execs without arguments of its own, for example
  an amd-tracking DeepSeek V4.1 recipe's `TS_BIN` (put `TS_BIN=<toolkit>/profiling/prof.sh`,
  `PROF_WRAP_BIN=$(command -v ts)` and `PROF_TRACE_OUT` in the server job's `--env-file`;
  `PROF_WRAP_MODE=att` makes it `prof.sh att <launcher> ARGS...` instead, an ATT capture of a serving
  process selected by the `ATT_*` variables below, into `ATT_OUT_BASE`, which this mode requires (exit 2
  without it; any other `PROF_WRAP_MODE` exits 2 too). rocprofv3 decodes each process's trace as that
  process exits, so the server's stop must leave it the time (`serving/server-job.sh` sends SIGTERM
  to the group and SIGKILL after `SERVER_JOB_KILL_WAIT`, 40 s by default; its stall stop first sends each rank
  SIGTERM, then SIGINT, and waits up to `SERVER_JOB_FINALIZE_WAIT`, 60 s, for the ranks to finalize). rocprofv3
  attach mode (`--attach PID`) does not work on a TokenSpeed rank: the scheduler process has no
  `rocp-bg-attach` thread even when started with `ROCP_TOOL_ATTACH=1 HSA_TOOLS_DISABLE_REGISTER=0`.
  Kernel durations in such a trace include a per-kernel tracing cost: estimate it as (traced minus
  untraced step time) / kernels per step before reading absolute times.
- `soak-rocprof.sh CMD [ARG...]` — runs CMD (a test file's pytest or torchrun) under `prof.sh trace` in
  collection windows with a served traced start's rocprofv3 options (`--disable-signal-handlers true
  --collection-period-unit msec`, one `DELAY:TIME:1` triplet a window from `prof.sh windows SPEC 1000`), so
  rocprofv3 traces every rank torchrun starts, one CSV a process. It is `tokenspeed/tests-job.sh`'s
  `TESTS_JOB_WRAP` for a soak under the tracer (a hang seen only under tracing): `TESTS_JOB_WRAP="bash
  $TK/profiling/soak-rocprof.sh"` with `SOAK_TK` the toolkit, `SOAK_TRACE_OUT` the trace directory (must not
  exist) and `SOAK_TRACE_WINDOWS` comma-separated `DELAY:TIME:REPEAT` seconds (e.g. `60:5:1,15:5:30`), each
  required. Exit: CMD's status under rocprofv3; 2 when a variable is missing or the windows are refused.
  Tests: `test_soak_rocprof.py`.
- `prof.sh att <cmd>` — ATT capture. Resolves ROCm without requiring `/opt/rocm` to exist
  (works on therock images, where ROCm lives inside the venv, and with an unpacked image
  runtime's `$ROCM_PATH` when it holds `bin/rocprofv3`; the trace mode resolves it the same way). Every capture archives its
  effective config and environment beside the output, so a trace can always be traced back
  to the settings that produced it.
- `att.json` / `att-probe.json` — two buffer sizes. Start with `att-probe.json` when you are
  still working out placement and just need to see whether anything is captured at all; use
  `att.json` once the capture matters. Select with `ATT_CONFIG_PATH`.
- `att_analyze.py` — parses the per-instruction stats CSV and reports the breakdown for the
  hot loop body. On gfx950 the decoder counts each executed `s_barrier` twice, so a loop's
  barriers carry twice the loop's hitcount and an exact match leaves them out:
  `--barrier-hit-factor 2` counts them in the loop (`BARRIER_HIT_RULE`). The region is the hitcount with the largest hitcount x
  instructions, which on two trees of one kernel can be the whole kernel on one and its K loop on the other:
  the choice is printed on stderr (with the first instruction's hitcount, and a warning when the whole
  kernel was chosen beside a loop), and `--loop-region loop|kernel` pins the kind of region (`LOOP_REGION_RULE`;
  `--loop-hitcount H` pins the number; `--json-out` records it as `loop_selection`). Global-to-LDS copies (gfx950's
  `buffer_load_* ... lds` and `global_load_lds_*`, gfx1250's `global_load_async_to_lds_*`) are the
  `DMA (global→LDS)` category, not `buffer_load` (`GLOBAL_TO_LDS_RULE`). `--stages RULES.json` instead splits every
  executed instruction of a kernel
  (a persistent kernel's task loop, say) into stages by the inline call stack the decoder puts
  in the Source column (each frame labelled `file:def:line`, the def read from the source file;
  `--source-remap OLD=NEW` when the sources moved), with each stage's latency split into memory
  waits (s_waitcnt family), synchronization (s_barrier / s_sleep and frames a `sync` rule names,
  such as a flag-poll function), issue (the rest) and idle, plus its top instructions by stall.
  `--mnemonics N` adds, per stage, its decoder idle as a percentage of its latency and the N
  mnemonics with the most latency (instructions, hits, latency, share of the stage's latency;
  `top_mnemonics` in `--json-out`), for example to see whether a stage's time is in waterfall
  code (`v_readfirstlane_b32`, `s_and_saveexec_b64`) or in its loads and waits.
  `--waves UI_DIR` (the decoded `ui_output_agent_*_dispatch_*` directory, one per CSV) adds
  per-wave wall time of each stage and when it ran, in µs at `--clock-mhz`. `--timeline WAVE`
  (with `--waves`; WAVE a wave file's stem such as `se0_sm0_sl0_wv0`) adds that wave's stages in time
  order: each run of consecutive instructions of one stage with its start from the wave's begin and
  its length in µs; `--timeline-merge NAME=STAGE|STAGE...` (repeatable) counts those stages as one
  phase NAME (a tile loop's stages, say), and `--timeline-min-us U` joins a run shorter than U to the
  run before it, so a phase interrupted by a short other stage stays one run. `--vmem-bursts UI_DIR` (one
  decoded directory per CSV, in the plain hot-loop mode) adds how each traced CU's vector-memory loads reach
  its memory pipeline: every wave's load issues of the CU merged in time order and cut into bursts at gaps
  longer than `--burst-gap` cycles (default 200), each burst's composition by load class (width, `+lds`
  for a global-to-LDS copy: `VMEM_CLASS_RULE`), its span, cycles per issue and the cycles its waves waited
  to issue (the decoder's stall column), grouped by composition (`VMEM_BURST_RULE`; `vmem_bursts` in
  `--json-out`). `--waitcnt-counters` splits the loop's `s_waitcnt` time by the counters
  each wait names (`vmcnt`, `lgkmcnt`, `vmcnt+lgkmcnt`; `WAITCNT_COUNTER_RULE`; `waitcnt_counters` in
  `--json-out`). `--mfma-regions` splits each kernel's executed instructions in address order into the
  prologue (before its first MFMA), the body (first to last MFMA) and the epilogue (after its last MFMA), each
  region's cycles a wave by category (waves: the entry instruction's hitcount; `MFMA_REGION_RULE`;
  `mfma_regions` in `--json-out`), so a looped K walk and a fully unrolled one compare per wave. Rule format in the module
  docstring. Also the **shared opcode taxonomy**: `am/parse_am_itrace.py` and
  `am/compare_att_itrace.py` import it rather than restating it, and record its SHA-256, so
  a simulator-vs-hardware comparison cannot be measuring two different bucketings.

## Gotchas that will cost you a capture

**`--att-target-cu` selects a WGP, not a CU, on gfx10 and later.** The option name is
historical and was never updated. If you are reasoning about which compute unit you
targeted, you are reasoning about the wrong unit.

**SIMD selection depends on the GPU generation.** On gfx10 and later, `ATT_SIMD_SELECT` is
the ID of one SIMD in the target WGP. Covering all four takes four separate captures
with IDs 0 through 3.

On gfx9 (including gfx950), the selector is a bitmask for the four SIMDs of the target CU.
An explicit `ATT_SIMD_SELECT=0` enables none, `1` selects SIMD 0 and `15` enables all four.
The wrapper exports an explicit value even when it is zero. Leaving it unset lets rocprofv3
handle the config, so a zero in the archived config alone does not prove that zero was
exported. Check `ROCPROF_ATT_PARAM_SIMD_SELECT` in `effective_att_environment.txt`.
Even with all four enabled, the target CU may see no waves. `ATT_SHADER_ENGINE_MASK` selects
the shader engines whose target CU is traced. With many engines, check for
`Data Lost ... bandwidth` and `Wave incomplete` warnings before trusting totals.

`ATT_KERNEL_ITERATION_RANGE` counts dispatches per kernel, so `ATT_KERNEL_REGEX='.*'` with one
range takes that dispatch of every kernel. The rocpd kernel tables of an ATT run can be empty;
the first row of each `stats_*_dispatch_<id>.csv` names the kernel of that dispatch.

Related: rocprofv3 1.2.2 guards the SIMD export with a truthiness check, so SIMD ID **0**
falls through to the gfx10+ default of SIMD 3 even when the config says 0. `prof.sh` works
around it by exporting `ROCPROF_ATT_PARAM_SIMD_SELECT` explicitly — if you drive rocprofv3
yourself, you have to do the same or you will silently decode the wrong SIMD.

**Undecoded dispatches.** A null `code` in a dispatch's `code.json` and a header-only
`stats_*.csv` tell you there are no attributed instructions. They do not identify the cause.
For each null listing, `prof.sh att` reports what it found in that dispatch's UI directory:

- **No wave files** with `"wave_filenames":null` in `filenames.json` means an empty capture.
  Check placement and SIMD selection. Occupancy and realtime files can still be present.
- **Wave files present but no instructions attributed** means there is at least one
  `se*_sm*_sl*_wv*.json`. Check the decoder log. For example, rocprofv3 1.4.2 decodes at
  process exit and can report `disassembly.hpp:246 code: 2 failed: INVALID_ARGUMENT`
  (`amd_comgr_create_disassembly_info`) and `Unable to load codeobj`. Those errors can also
  occur in an empty capture. Waves without program counters cannot be attributed later.
- **Wave capture unknown** means neither wave files nor an explicit null wave index was found.

`undecoded_dispatches.txt` lists all affected directory names, one per line. The wrapper
exits 3 by default. `ATT_ALLOW_UNDECODED=1` keeps the warnings and list but exits 0.
Ranks decode independently. Use the decoded dispatches where representative, or archive
the capture before trying again. Byte-identical code objects have decoded in other ranks
and loaded in a fresh process. Changing the output path length, using a symlinked output
directory and disabling the cache (`AMD_COMGR_CACHE=0`) did not prevent those failures.

**`prof.sh` refuses to start if its output directory already exists.** This is deliberate:
trace data is never rotated or deleted implicitly. Archive the previous capture before
taking the next one. `ATT_OUT_BASE` names the capture's directory and is required (exit 2
without it).

**Never pipe `llc` or `rocprofv3` output into `grep -q` under `set -o pipefail`.** `grep -q`
exits at its first match, which kills the writer with SIGPIPE; the pipeline reports exit
**141** and a perfectly good binary or run is rejected. The failure is maddening because it
depends on output length — a short output is fully buffered and survives, a long one does
not, so the same idiom "works" in one probe and fails in the next. Read the output into a
variable in full, then match against it:

```bash
out="$(llc --help-list-hidden 2>&1 || true)"
grep -q -- "$FLAG" <<<"$out"
```

## Environment

| Variable | Effect |
| --- | --- |
| `ATT_OUT_BASE` | ATT output directory (required) |
| `ATT_CONFIG_PATH` | which config to use (default `att.json` beside `prof.sh`) |
| `ATT_KERNEL_REGEX` | only trace kernels matching this |
| `ATT_KERNEL_ITERATION_RANGE` | pick the steady-state dispatch, not a cold warm-up one (counted per kernel, so `.*` with one range takes that dispatch of every kernel) |
| `ATT_KERNEL_EXCLUDE_REGEX` | skip kernels matching this (setup kernels a `.*` filter would also take) |
| `ATT_ALLOW_UNDECODED` | `1`: a capture with undecoded dispatches (`undecoded_dispatches.txt`) warns and exits 0 instead of 3 |
| `ATT_BUFFER_SIZE` | trace buffer size (hex string), to fit a capture over many shader engines |
| `ATT_TARGET_CU`, `ATT_SHADER_ENGINE_MASK`, `ATT_SIMD_SELECT` | placement (see the WGP note above) |
| `ATT_PERFCOUNTERS`, `ATT_PERFCOUNTER_CTRL` | counter collection alongside the trace |

## Tests

```bash
cd profiling && python3 -m pytest test_att_analyze.py test_dist_timing.py test_stack_sample.py test_analyze_trace.py test_gpu_activity.py test_gpu_activity_metrics.py test_graph_event_smoke.py test_prof_att.py test_prof_rocm.py test_numa_placement.py test_soak_rocprof.py test_hip_flag_defaults.py -q    # no GPU required
```

### Correlate a served dispatch with ROCm activity

Set `PROF_TRACE_PAIRED=1` on a diagnostic job to switch `prof.sh trace` from the normal kernel CSV to one RocPD database per process. This requires a fresh `PROF_TRACE_OUT` and explicit collection periods in `PROF_TRACE_EXTRA`. It enables `--kernel-trace --hip-runtime-trace --hip-graph-trace --hip-event-trace --memory-copy-trace --output-format rocpd`. Direct CSV lacks the graph summary and event dependencies on some builds. Keep each database including the HIP regions, process, thread, agent and symbol tables. The wrapper takes a clock sample before exec. Take its mate after all profiled processes have finalized, on the same host in the same time namespace.

The following is for an existing authorized job with `TK` pointing at this checkout. Supply a fresh absolute `CAPTURE`, `PERIODS` as delay:duration:repeat triplets in seconds from that build's measured rank starts and warmup through the allowed sending period, and the real launch command as positional arguments. Keep the job's signal handling options in `TRACE_OPTIONS`. No timing defaults choose the sampled work.

```bash
set -euo pipefail
periods=$("$TK/profiling/prof.sh" windows "${PERIODS:?}")
PROF_TRACE_OUT="${CAPTURE:?}" PROF_TRACE_PAIRED=1 PROF_TRACE_EXTRA="${TRACE_OPTIONS:-} --collection-period $periods" "$TK/profiling/prof.sh" trace "$@"
```

For a managed server run the command below in the driver after shutdown, including after a signal stop. The launcher's exit alone need not mean the ranks have flushed.

```bash
set -euo pipefail
python3 "$TK/profiling/analyze_trace.py" --clock-sample "$CAPTURE/after.json"
```

Both files are [monotonic, boot, Unix, monotonic] ns, the tightest of 32 bracketed reads. `analyze_trace.trace_clock` intersects the boot minus monotonic bounds. A suspend, a wall step, different hosts or a different profiler clock can invalidate the join. Require marker agreement in the launch itself. `rocpd_tables`, `rocpd_index`, `rocpd_calls` and `rocpd_overlap` use the physical tables of one finalized RocPD process (3.0.4/3.0.5 layout). The process and thread foreign keys resolve to native IDs. The correlation key is the event's `stack_id`, as exported by `rocpd convert`. Use the [paired device reduction](../tokenspeed/step-timing/README.md#paired-device-reduction) for the eight-rank step join and coverage policy.

`rocpd_link_error` checks identities without making a timing claim. Resolve each activity's event to one positive API stack in the same process and native thread. A graph needs one summary with the observed kernel count, the same positive executable on every child and distinct nonnegative node ordinals within the call. Node zero is valid (ROCprofiler SDK `fwd.h`, `rocprofiler_graph_node_id_t`). Hardware queues, stream IDs, host handles and capture generations are different identifiers. A graph summary's queue zero provides no proof of the launch queue. Read the API interval, barrier record, graph summary and asynchronous kernel or copy interval separately. `rocpd_residual` enumerates every kernel or copy outside the validated API set by table and row ID, including orphans and ambiguous stacks.
