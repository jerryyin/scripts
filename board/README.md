# board/ — exclusive access to, and health of, a shared GPU board

Everything to do with **getting a GPU board to yourself and keeping it in a state worth
measuring on**. If a script answers "may I touch the device right now?", "who else is
touching it?", "is this board tuned?", or "is the host's disk and memory free enough to
run on?", it belongs here.

```
board/
├── README.md              # this file
├── gpu-lock               # run a command under an exclusive flock on the shared lock file
├── leased-job.sh          # run one GPU job under gpu-lease (and a lock), recording the wait
├── gpu-job.sh             # its inner step: core dumps off, disk floor, snapshots before and after
├── test_leased_job.sh     # their tests (no GPU needed)
├── test_gpu_job.sh
├── stand-ins/             # their stand-ins of gpu-lease, the lock and amd-smi/rocm-smi (also serving/capture-equivalence.sh --board's)
├── gpu-contention.sh      # who else holds /dev/kfd right now, from the HOST namespaces
├── port-scan.py           # which loopback TCP ports this host drops (a server's port block before a lease)
├── test_port_scan.py      # its tests (loopback only, no GPU needed)
├── gpu-wait.py            # wait until N GPUs are idle; or snapshot who is on them
├── test_gpu_wait.py       # its tests (no GPU needed)
├── gpu-queue              # claim GPUs once on a shared host, run queued jobs back to back
├── test_gpu_queue.py      # its tests (no GPU or docker needed)
├── gpu-hold.py            # gpu-queue's memory holder
├── test_gpu_hold.py       # its tests (no GPU needed)
├── memgate/
│   └── sitecustomize.py   # makes a server's ranks wait for gpu-hold before large allocations
├── test_memgate.py        # its tests (no GPU needed)
├── no-gpu/
│   ├── no-gpu-run         # run a command with every /dev/kfd and /dev/dri open refused and logged
│   └── nokfd.c            #   its LD_PRELOAD shim (built on first use)
├── test_no_gpu.py         # its tests (no GPU needed)
├── lock-guard/            # make an UNLOCKED device launch fail by construction
│   └── README.md          #   the two layers, and the /proc/locks trap
├── host-cleanup/          # free a shared host's disk and /dev/shm of idle, reproducible data
│   └── README.md          #   the tools, what idle and in use mean, cron lines, pitfalls
└── bringup/
    └── heliosr-b0/        # post-boot tuning for one specific board
        └── README.md      #   what it does and why it is not portable
```

## Files

For scheduler-managed SPUR machines, use [spur-run.py](spur-run.py) and see [Running test groups on SPUR](SPUR.md). SPUR assigns resources around a whole command or test group; the idle-GPU selection and memory holder below are for machines without a scheduler.

- `no-gpu/no-gpu-run [--log FILE] -- COMMAND` — runs CPU-only work (unit tests, offline compiles)
  while other users hold the GPUs: an LD_PRELOAD shim (`nokfd.c`, built into `$NO_GPU_CACHE`,
  default `~/.cache/no-gpu`, on first use) refuses every `open`, `openat`, `__open_2`, `__openat_2`
  and `fopen` (and their `64` forms) of `/dev/kfd` and `/dev/dri/*` with EACCES and logs `BLOCKED
  open PATH pid=PID` (default `$NO_GPU_CACHE/blocked.log`); GPU selection variables are unset and
  core dumps off. A device open through those entry points cannot succeed; one made by a raw system
  call or inside libc is not seen. TokenSpeed's test runner on top of it:
  `tokenspeed/cpu-tests/`. Tests: `test_no_gpu.py`.

- `gpu-wait.py N` — polls `amd-smi metric` until N GPUs show 0% graphics activity on
  `--confirm` consecutive polls, prints their indices and exits 0 (1 on `--timeout`). Memory
  other processes hold does not count; on a pick it logs who holds memory there (host PIDs,
  from KFD, also inside a container). Never signals anything. `--idle-by process` waits for
  no process in `amd-smi process` instead. `--snapshot` prints amd-smi's process list as JSON. A held host-wide lock (`--host-lock`)
  makes every GPU busy; `--hip` prints HIP ids (see below). It does not read per-GPU
  `gpu-lease` locks, so on a host that has them a GPU another user leased can read idle.
  Tests: `test_gpu_wait.py`.
- `gpu-queue` — a job queue for a shared host with no scheduler, where GPUs a job releases are
  taken by other users' queues before anyone can start the next job, and idle GPUs reserve
  nothing because other launches do not check. `gpu-queue serve DIR --count N --container NAME`
  runs on the host and holds no GPU while the queue is empty. When a job is pending it waits for
  N idle GPUs (`gpu-wait.py N --hip`), then runs every pending job on those GPUs
  oldest first, each starting the moment the previous one exits, including jobs queued while
  earlier ones run; it releases when the queue is empty. A local serve holds the claimed
  GPUs' free memory from the claim until the queue is empty; while one of our processes starts on
  them it gives that process the memory but keeps each GPU's free memory capped until it signals it
  is ready (`GPU_QUEUE_READY`), so another tenant cannot take them between jobs or during a load.
  `--reclaim-after SECONDS` (host serve with `--container` only, and only where every GPU process
  is yours): when a pending job has waited that long, `serve` stops every `/dev/kfd` holder on the
  host outside `--container` (SIGTERM, SIGKILL after `--reclaim-grace`, through `sudo -n` unless
  root), logs each, and waits again. `gpu-queue add DIR [--name NAME] [--count N] -- COMMAND` (or
  `--file SCRIPT`) and `gpu-queue status DIR` run where DIR is local, normally inside the container.
  One serve runs per DIR (it holds `DIR/serve.lock`), and `add --count N` starts one for N GPUs
  when none runs (with the `--idle-by`, `--confirm` and hold options given to `add`); it exits
  when the queue empties. `--peers PARENT` (or `GPU_QUEUE_PEERS=PARENT`; passed on by `add`; local
  serves only) lets several DIRs directly below PARENT run at once without claiming the same GPUs: a serve holds
  `DIR/claim` (a flock'd JSON file) from its claim until it releases and leaves out the GPUs of every other held
  `PARENT/*/claim`; of two overlapping claims the later retreats. `status` shows a held claim; `gpu-queue --help` has the
  protocol. Without `--peers` and `GPU_QUEUE_PEERS`, serves of different DIRs do not see each other's claims, so share one DIR.
  Jobs get `HIP_VISIBLE_DEVICES` and the serve's environment,
  not the caller's, so a job script sets up its own directory and environment; output and exit
  status land in `DIR/done/` or `DIR/failed/`. A local serve stopped by SIGTERM, SIGINT or SIGHUP
  (or failing with an error) stops its memory holder's process group and releases `DIR/serve.lock`;
  on a signal it logs one line and exits 128+signal. It does not signal the running job: stop the
  serve's process group to stop both. Tests: `test_gpu_queue.py`.

  `gpu-queue` is for hosts without per-GPU leases. Its claim (`gpu-wait.py`) checks only the
  single `--host-lock` file, so where other users lease GPUs through `gpu-lease` it would take GPUs
  they hold; there, run each job under `gpu-lease run` instead (see `gpu-lock` below).

  The simplest setup runs everything inside the container: amd-smi there sees every GPU, so
  the idle check and HIP numbering work, and the log lands in `DIR/serve.log` where `status`
  reads it. A container cannot see other containers' processes, so `--reclaim-after` needs a
  serve on the host.

  ```bash
  # inside the container (no reclaim); starts a serve for 4 GPUs unless one runs:
  board/gpu-queue add /path/queue --count 4 --name numerics -- 'cd /work && ./run-numerics.sh'
  board/gpu-queue status /path/queue   # waits per job, the serve, its last line, STALE if none
  # or on the host, once (survives logout), with reclaim:
  nohup setsid board/gpu-queue serve /path/in/container/queue --count 4 --container <name> \
      [--reclaim-after 1800] > /dev/null 2>&1 < /dev/null &
  tail -f ~/.local/state/gpu-queue/<name>.log
  # inside the container, any time:
  board/gpu-queue add /path/in/container/queue --name numerics -- 'cd /work && ./run-numerics.sh'
  board/gpu-queue status /path/in/container/queue
  ```

  **Start guard (opt-in).** By default the holder leaves 240 GiB free per GPU while our process
  starts, and another tenant's launch that fits in that takes it. `serve` (and `add --count`)
  `--hold-busy-free-cap GIB --hold-gate-ranks N` keeps free memory at most GIB during the start:
  below the smallest amount other tenants take at once, and above the largest single allocation our
  server makes outside its gated calls (the holder's children re-check every 50 ms, so growth in
  smaller steps is followed). It exports `GPU_HOLD_GATE=DIR/hold.gate`. The job must then put
  `board/memgate` first on the server's `PYTHONPATH` and name the server's gate table in
  `GPU_HOLD_GATE_TABLE` (TokenSpeed's: `tokenspeed/memgate-gates.json`, which says why each call is
  gated): every rank (also multiprocessing spawn children) imports memgate as `sitecustomize` (and
  runs the one it shadows) and waits at the gate before each call the table lists, under the
  table's phase. When all N ranks wait at a phase the holder releases everything and lets them go;
  a rank at another phase waits for the next round. After a phase the holder caps again, after
  `kv` (the free-memory profile that sizes the KV cache) it yields, so the table must gate every
  large allocation and every free-memory read that sizes something before `kv`. The server is not
  changed. A rank waits at most `GPU_HOLD_GATE_TIMEOUT` seconds (900). A missing table, or a table
  entry the server lacks, is an error memgate prints and the holder logs. Without the shim a gated
  serve starves the server's weight allocation: use both or neither. Tests: `test_memgate.py`,
  `test_gpu_hold.py`, `tokenspeed/test_memgate_gates.py`.

  To keep the GPUs across a sequence of experiments, queue the next job before the current one
  finishes; a job queued after the queue empties waits for a fresh claim.
- `gpu-lock` — wraps a command in an exclusive `flock` on a shared lock file so only one
  wrapped application runs at a time. Cooperative, not a security boundary: anything
  launched without the wrapper bypasses it. That gap is what `lock-guard/` closes.
  On a host whose users lease each GPU through amd-tracking's `gpu-lease` (per-GPU
  `gpu-<N>.lock` files beside it, with an `AGENTS.md` of rules, as in `/data/lock`), that lease is
  the lock the other users see: run GPU work under `gpu-lease run --gpus <set> --name <name> --`
  and use `gpu-lock` only inside it, where it still keeps your own other containers waiting. Do not
  pass the per-GPU files to a tool that takes them itself inside a lease; a nested attempt
  contends with your own holder.
- `leased-job.sh <record-dir> <command...>` — runs one GPU job the way the `gpu-lock` entry above
  says to on a `gpu-lease` host: `gpu-lease run --gpus $HIP_VISIBLE_DEVICES --name
  $GPU_LEASE_PREFIX<name> --wait $GPU_LEASE_WAIT -- [$GPU_LEASE_LOCK] gpu-job.sh <record-dir>
  <command...>`, and records into `<record-dir>` when the lease was requested, granted and released,
  the lease's job directory, the GPU set (`gpus`) and its exit status (the command's, 75 not
  admitted, 124 stopped as idle). `GPU_LEASE_SETS="0,1 2,3 4,5 6,7"` instead queues the job for every
  candidate set at once (one `gpu-lease run` each) and runs it once, on the first set granted, which
  it records in `gpus` and passes as `HIP_VISIBLE_DEVICES`; the requests still waiting are stopped,
  and with none granted it exits 75. `GPU_LEASE_AFTER=NAME` queues the request behind one of our own leases: it waits until no `gpu-lease run ... --name NAME` process is left (polled every `GPU_LEASE_AFTER_POLL_S`, default 30 s; bounded by `GPU_LEASE_AFTER_MAX_S`, then exit 75) and records `lease-after-released-utc`. `GPU_LEASE_WAIT_STATUS_EVERY_S=N` (default off) samples `gpu-lease status` every N s while the job waits, from the request until `gpu-job.sh` starts (`lease-status-waiting.txt`: who holds the GPUs while it queues). `GPU_LEASE_SOLE=FILE` holds a lock on FILE from the request to the job's end, so a second job naming the same file (one caller's second lease while its first still waits) exits 2 at once. A re-queue with the same `<record-dir>` keeps the earlier lease's records: before requesting, it moves the once-per-lease files (the `lock-*` records, `gpus`, `rc`, `pgid`, `lease-dir` and `gpu-job.sh`'s `times.txt`, `settings.txt`, `gpucore.txt` and `*-before.txt`/`*-after.txt` snapshots) into the earlier lease's own `lease-<UTC>/` job directory, so the top-level names are the latest lease's and each earlier lease's are under its directory with the same names; the time series (`lease-status-waiting.txt`, `lease-status-during.txt`, `host-cpu.jsonl`, `host-cpu.err`, `gpu-metrics.jsonl`, `gpu-metrics.err`) are appended to by every lease and stay on top, holding all of them. The name prefix, the wait, the inner lock and the candidate sets
  are the caller's policy: a project keeps a thin wrapper that sets them (one user's lock only for a
  job on every GPU, a longer wait, the aligned groups of a GPU count). `gpu-job.sh`
  is the step it runs inside the lease: core dumps off (CPU and GPU), a free-disk floor, `amd-smi`,
  `rocm-smi`, `df`, `/proc/meminfo` and `gpu-lease status` snapshots before and after (the lease status is the only
  one that names other users' GPU processes from inside a container), with `GPU_JOB_LEASE_STATUS_EVERY_S=N` also
  every N s while the command runs, with each NUMA node's MemFree and page cache, the host's MemFree and MemAvailable and its reclaim, compaction, migration and THP counters (every `compact_*`, `pgmigrate_*`, `thp_*`), stopped with it (`lease-status-during.txt`: the host's other jobs and the host memory they leave over the whole job), with `GPU_JOB_HOST_CPU_EVERY_S=N` (default off) every N s the host's CPU load from other processes and the job's host-thread placement (`host-cpu.jsonl` from `profiling/numa_placement.py host-sample`, its `FORMAT_RULE`: `/proc/stat` per NUMA node, `/proc/loadavg`, every process not the job's with its CPU seconds since the previous sample, the top `GPU_JOB_HOST_CPU_TOP` (default 50) by pid, and each thread of the job that ran or moved with its affinity, last CPU, that CPU's node and CPU seconds; each process's full command line, each job thread's name and each affinity list written once, in a table line; the job is `JOB_RULE`'s: the command's tree and every process that inherited the `GPU_JOB_HOST_CPU_JOB` token gpu-job.sh then exports, so the admission sampler, which detaches from the tree, and the lease poller are the job's, not other processes; read a window, of this format or the earlier one, with `numa_placement.py host-window`), with `GPU_JOB_GPU_METRICS_EVERY_S=N` (default off) every N s the job's GPUs' power, clocks, temperatures and busy share from the amdgpu hwmon sysfs alone (`gpu-metrics.jsonl` from `profiling/gpu_activity.py gpu-sample`, its `GPU_METRICS_RULE`: per GPU by HIP ordinal and PCI bus `power1_input`, `freq<n>_input` by label (sclk, mclk), `temp<n>_input` by label (junction, mem), `gpu_busy_percent` and each sample's read time; a header per lease with the power cap, performance level, `pp_dpm_sclk`/`pp_dpm_mclk` levels, partitions, VBIOS and firmware versions; no amd-smi, nothing opens `/dev/kfd`, so it is never a GPU process; read a window with `gpu_activity.py gpu-window`), and a SIGTERM from the lease
  passed to the command with the after-step still recorded. `GPU_JOB_ROCR_VISIBLE=1` hands the command the
  leased GPUs as `ROCR_VISIBLE_DEVICES` with `HIP_VISIBLE_DEVICES` unset, for Triton's Proton profiler, which
  refuses `HIP_VISIBLE_DEVICES` on AMD GPUs (TokenSpeed's `tokenspeed_kernel.benchmark.ci` uses it by default).
  Variables, defaults and recorded files
  are in their headers. Both are one `main` function run by their last line, so a checkout that
  rewrites one while a job runs does not change that job. Tests: `test_leased_job.sh`,
  `test_gpu_job.sh`, with the stand-ins in `stand-ins/`; `serving/capture-equivalence.sh --board` captures both
  scripts' records under the same stand-ins, so two trees' records compare byte for byte.
- `host-cleanup/` — deletes reproducible data that nothing has touched for a while and no
  process has open: kernel caches, compiler dumps, builds, per-run installs, clean pushed
  clones, staged `/dev/shm` copies, stale `/tmp`; links duplicate files. See its
  [README](host-cleanup/README.md).
- `gpu-contention.sh` — reports how many processes hold `/dev/kfd`, split into *ours* and
  *foreign*. `--selftest` drives every branch against synthetic `/proc` fixtures and needs
  no GPU, no docker and no privileges.
- `port-scan.py [--block HTTP ...] [--ports P,...] [LO HI] [--timeout 0.3] [--host 127.0.0.1] [--json FILE]` —
  which loopback TCP ports this host drops: each free port asked is listened on and connected to; a connect that
  times out is a dropped port (a host rule such as Kubernetes' NodePort DNAT on 30000-32767 drops the SYN), a port
  in use is not judged, any other connect error is listed apart. `--block HTTP` asks a TokenSpeed server's whole
  port block in TokenSpeed's port layout, HTTP - 90 (its distributed-init port) to HTTP + 1000 (its NCCL port);
  run it on each HTTP port before a lease binds them. Exit 0 with no dropped port, 1 with one, 2 on a usage error;
  importable `scan(ports, host, timeout, connect)`. Tests: `test_port_scan.py`.

## The MI350X host: amd-smi's process list and its numbering are both wrong for this

- `amd-smi process` there lists every process on every GPU (all eight show the same thirteen
  PIDs, including one 246 GB holder), so `--idle-by process` never sees a free GPU while anyone
  runs anything. The default reads activity from `amd-smi metric` and memory holders from KFD's
  `/sys/class/kfd/kfd/proc/<pid>/vram_<gpu_id>`.
- HIP enumerates GPUs in KFD topology order (`/sys/class/kfd/kfd/topology/nodes`, CPU nodes
  skipped). There HIP 0..7 are amd-smi 3, 0, 2, 1, 7, 4, 6, 5: different for every device, but the
  same *sets* {0-3} and {4-7}, which hides the mismatch until a job asks for a subset. Passing
  amd-smi indices to `HIP_VISIBLE_DEVICES` puts the job on someone else's GPUs. `--hip` maps by PCI
  bus address; checked against torch's `pci_bus_id` for all eight devices.

## The contention probe must run in the HOST pid namespace

`gpu-contention.sh` is host-only in live mode, and this is a correctness requirement rather
than a convenience. Running it through `docker exec` makes **both halves of its answer
unsound**:

- a container's PID namespace cannot see neighbouring `/dev/kfd` holders at all, so the
  foreign count silently reads zero — the most dangerous possible wrong answer;
- container-relative cgroup paths do not contain the container ID, so the ownership test
  cannot classify what little it does see.

The script proves it is in a different PID namespace from the target container before it
reports any count, and refuses otherwise. Do not "fix" that check by relaxing it.

Ownership is decided by a positive property a neighbour cannot exhibit: either the holder's
cgroup names our container, **or** it is in *all* of the container's namespaces. Requiring
all of them matters — a container on host networking shares its network namespace with
every process on the box, so matching on that alone would call every tenant "ours" and the
probe would never refuse again. Anything unreadable counts as foreign.

## Configuration

| Variable | Used by | Default |
| --- | --- | --- |
| `GPU_CONTENTION_CONTAINER` | `gpu-contention.sh` | none — pass the container as argument 1 or set this |
| `GPU_LOCK_FILE` | `gpu-lock`, `gpu-wait.py` (`--host-lock` default), `lock-guard/` build, `demonstrate-guard.sh` | `/data/lock/amd-gpu.lock` |
