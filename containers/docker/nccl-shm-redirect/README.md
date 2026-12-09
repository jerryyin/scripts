# nccl-shm-redirect

An `LD_PRELOAD` shim that moves RCCL's `/dev/shm/nccl-*` segments to another directory.

**Why.** Each RCCL rank (librccl.so.1, NCCL 2.30.7) creates one 41,288,064-byte segment (the proxy ops pool) at the
hard-coded path `/dev/shm/nccl-XXXXXX`. In a container restarted with Docker's default 64 MB `/dev/shm` two ranks do not fit and
communicator init dies with `Error while creating shared memory segment /dev/shm/nccl-... (size 41288064), error: No space left on device (28)`.
`NCCL_SHM_DISABLE`, `NCCL_CUMEM_ENABLE` and `NCCL_CUMEM_HOST_ENABLE` do not avoid it. The shim matters only while `/dev/shm` is too small;
with `shm_size: 16g` (as in the toolkit's docker-compose) it is not needed.

**What it does.** `open`, `open64`, `unlink`, `access` and `mkstemp` on a path starting `/dev/shm/nccl-` use
`$NCCL_SHM_REDIRECT_DIR/nccl-...` instead. `mkstemp` hands back the `/dev/shm/nccl-XXXXXX` name (random suffix filled in), so every
process that preloads the shim and opens that name maps the same file. Other paths, and every path when `NCCL_SHM_REDIRECT_DIR` is unset, pass through.
The directory must exist and be on a filesystem with room (about 41 MB a rank), e.g. a per-job directory on a disk or a larger tmpfs.

**Use.** Build once, then put both variables in the job's environment, i.e. in the `--env-file` given to the toolkit's
`serving/manage_server.py run`:

```
./build.sh OUT_DIR            # prints OUT_DIR/nccl_shm_redirect.so and its SHA-256
# env file:
LD_PRELOAD=OUT_DIR/nccl_shm_redirect.so
NCCL_SHM_REDIRECT_DIR=<per-job directory, created beforehand>
```

Every process of the server (all ranks) must have both variables. Use a directory per job so a crashed job's leftover segments do not mix with the next one.

**Test** (no GPU, no RCCL): `./test_nccl_shm_redirect.sh` builds the shim into a temp dir and runs two processes (`shm_helper.c`): one `mkstemp`s
`/dev/shm/nccl-XXXXXX`, `posix_fallocate`s 41,288,064 bytes, maps it `MAP_SHARED` and writes a pattern; the other opens the name, maps it and verifies the pattern.
It asserts the file is in the redirect directory, nothing was created under `/dev/shm`, `unlink` removes the redirected file, a `/dev/shm/other-XXXXXX` path is untouched, and that the shim passes through when `NCCL_SHM_REDIRECT_DIR` is unset.
