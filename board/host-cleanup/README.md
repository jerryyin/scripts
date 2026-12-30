# host-cleanup — keep a shared GPU host's disk and memory usable

A shared host fills its disk and its RAM-backed `/dev/shm` with things that can be recreated: kernel caches, compiler dumps, build directories, per-run Python installs, staged model copies, exported images, idle clones. These tools delete such items only when nothing has touched them for a while and no process has them open, and keep a list of every deletion.

Every tool takes `--dry-run`, which writes the list without deleting. Run them as root (`sudo -n`) to see every process and cover other users' files; as a normal user they cover only what that user can read.

| Tool | Deletes | Default idle limit |
| --- | --- | --- |
| [home-prune.sh](home-prune.sh) `HOME_DIR` | Reproducible items in one home: Triton kernel-cache entries and comgr files, Triton IR dumps outside caches, build directories, `~/.cache` pip/uv/cargo-target caches, exported image tars (`sgl-<hex>.tar`) and packed environments (`venv-*.tar.zst`), per-run Python installs (`site-*`, `venv*`), and clean, fully pushed git checkouts | 24 h; installs 48 h |
| [shm-prune.sh](shm-prune.sh) | Top-level `/dev/shm` entries (staged models, shared-memory spill) of at least 1 MB | 6 h |
| [tmp-prune.sh](tmp-prune.sh) | Top-level `/tmp` entries, except tmux, ssh, systemd and similar session entries; with `--root /var/lib/apport/coredump`, old crash dumps | 24 h |
| [kernel-cache-evict.sh](kernel-cache-evict.sh) `ROOT...` | Single Triton kernel-cache entries and comgr cache files anywhere under the roots | 3 days |
| [stale-scan.sh](stale-scan.sh) `[ROOT...]` | Reports cache, build, environment and temp directories by idle time; with `--delete` removes those past their category's limit | 3 d kernel caches and temp, 7 d builds and caches, 14 d environments |
| [vscode-prune.sh](vscode-prune.sh) `[HOME...]` | VS Code and Cursor remote-server versions except the newest and running ones | — |
| [dedup.sh](dedup.sh) `ROOT...` | Nothing: hard-links byte-identical write-once files of one owner (weights, archives, libraries, code objects, cache entries) to one copy; sparse placeholders are skipped; with `--results DAYS` also a finished run's result and log files (json, jsonl, csv, tsv, log, txt, out), such as benchmark exports copied from a job directory into a kept-results directory | unchanged for 24 h; result files for DAYS |
| [idle-tree.py](idle-tree.py) `ROOT...` | Reports the topmost directories in which no file was read or written for `--days` (default 30); with `--delete`, removes those that are reproducible (caches, builds, environments, downloads) or one-off run output (runs, sweeps, jobs, scratch, tmp, outputs, traces, profiles, logs, dry and mock runs, staging), and lists every other idle directory it keeps | given by `--days`; 7 for one-off agent output |
| [docker-image-prune.sh](docker-image-prune.sh) | Images no container uses that are re-pullable (they carry a registry digest) or dangling (no tag left), and build cache; tagged local builds are kept | stored 7 days ago |

[git-checkout-state.sh](git-checkout-state.sh) decides whether a checkout is reproducible (no uncommitted or untracked changes, HEAD on a remote branch, no stash in a main repository, ignored files only build or cache output). [lib.sh](lib.sh) holds the shared helpers: the idle-time measure, the open-file filter, state directories, locks and deletion.

## What "idle" and "in use" mean

- **Idle**: no regular file under the item was read or written within the limit (the newer of atime and mtime). Directories themselves never count, because listing a directory updates its own atime. Under a checkout's `.git`, only writes count, because any git command, this tool's own check included, reads those files.
- **In use**: some process has a file under the item open or memory-mapped, or has its working directory there (`lsof` and `/proc/*/{cwd,maps}`). In-use items are never deleted, whatever their age.
- An item without regular files has no age and is kept.

## State, logs and locks

Run state lives outside the repository in `~/.local/state/host-cleanup/` of the invoking user, also under sudo (override with `HOST_CLEANUP_STATE`). Each run writes `TOOL/[NAME-]YYYYmmdd-HHMMSS/` with its candidate and `delete*.txt` lists; `dedup.sh` appends every link it makes to `dedup/links.tsv`. Directories and lock files there are owned by the invoking user, so root (cron) and user runs share them. `locks/` holds one lock per job; a second concurrent run of the same job exits without doing anything.

## Scheduled runs

On the MI355 host the invoking user's crontab runs (the host clock is US Central):

```cron
17 5 * * *   sudo -n /home/zhuoryin/scripts/board/host-cleanup/home-prune.sh --no-checkouts /home/bangtliu >> /home/zhuoryin/.local/state/host-cleanup/home-prune.log 2>&1
43 */6 * * * sudo -n /home/zhuoryin/scripts/board/host-cleanup/shm-prune.sh --hours 6 >> /home/zhuoryin/.local/state/host-cleanup/shm-prune.log 2>&1
```

Per-user requests: bangtliu keeps their git checkouts and worktrees (asked 2026-12-26), so every `home-prune.sh` run on `/home/bangtliu`, scheduled or manual, passes `--no-checkouts`, and `idle-tree.py --delete` runs pass `--exclude /home/bangtliu` (it could otherwise remove a clean checkout inside an idle run-output directory); their caches, builds and dumps are still pruned by `home-prune.sh`.

## Pitfalls these scripts avoid

- **Your own scans make files look used.** Reading a file to hash or compare it updates its atime, and `relatime` then keeps that time for a day. Measure idle time before reading contents, and judge later runs by files the scan did not read (`stale-scan.sh` uses files under 10 MB; `idle-tree.py --writes-only-for` takes a list of files whose reads to ignore).
- **`git status` writes the index** when file times changed, which makes a checkout look modified; the checks use `git --no-optional-locks`.
- **Listed size is not disk size.** Test fixtures and placeholders are often sparse (hundreds of GB listed, nothing allocated), and hard-linked copies share one allocation; `du` and `find %b` count blocks, `ls` and `find %s` do not. Linking identical sparse placeholders frees nothing and ties together files a test may fill in place, so `dedup.sh` skips them and reports disk blocks.
- **`xargs du -sc | tail -1` undercounts**: `xargs` splits long lists across several `du` runs and `tail` keeps only the last subtotal. Sum every line instead.
- **`xargs` without `-r` runs its command once on empty input**: `du` then measures the current directory. Every delete uses `xargs -r`.
- **Parts of a Python installation look like caches and environments by name**: `site-packages` matched a `site-*` install-copy rule, and the standard library's own `lib/pythonX.Y/venv` module matched `venv*`, so idle interpreters (pyenv, uv-managed, standalone) and `~/.local` lost their packages or their `venv` module. An environment is now deleted only as a whole (a directory holding `pyvenv.cfg`, or one named like an environment), and nothing under `lib/pythonX.Y`, `site-packages` or `dist-packages` is ever a candidate on its own.
- **Installed tools look like builds, environments and disposable checkouts.** A Cursor or VS Code server's `node_modules/*/build` holds compiled native modules, a vim plugin has its own `build`, `~/.dotfiles`, `~/.pyenv` and `~/.nvm` are clean, pushed checkouts that the home's config or interpreters depend on, zsh's `site-functions` matched `site-*` and a typeshed stub package named `venv` matched `venv*`. A home's hidden top-level directories other than its caches (`.cache`, `.triton*`, `.ccache`, `.comgr-cache`, `.torchinductor-cache`, `.npm`) and every `node_modules` are therefore never candidates in `home-prune.sh`, `stale-scan.sh` or `idle-tree.py`, and a name alone is no proof: `site-*` must hold `*.dist-info` or `*.egg-info`, a venv-like name `pyvenv.cfg`, `conda-meta` or `bin/python`.
- **A repository's own metadata looks like run output**: `.git/logs` matches a `logs` pattern and git does not track it. Nothing inside a `.git` directory is deleted or searched.
- **The `awk 'NR==FNR'` two-file idiom breaks when the first file is empty**: every line of the second file is then read as part of the first. The open-file filter reads its list with `getline` instead.
- **`fs.protected_regular` blocks root from opening a user's file in `/tmp`** (and the reverse needs write access), which made a root run skip on a user-created lock; locks live in the state directory and are opened read-only.

## Tests

`python3 test_host_cleanup.py` runs every tool on temporary fixtures with controlled file times, including open files, dry runs, the install limit, checkouts in each state, linking and the idle-tree report. It needs git but no root and no GPU.
