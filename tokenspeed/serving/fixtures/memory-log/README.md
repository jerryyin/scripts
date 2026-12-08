# memory-log fixtures

`tp2-dump-cut.log`: the device-memory records of a TokenSpeed server run with `--memory-log --memory-watchdog-gib 1000
--memory-watchdog-min-interval-s 60` (TokenSpeed `6f75c8f51a8d8674647b9847491311fe8ced21db`, the campaign tools'
`agentic-baseline-vllm-mimic-tp2-c64.json` on the `tokenspeed-dspark5-tp2ep1.sh` recipe, 2 MI355X GPUs, attention TP2,
`--gpu-memory-utilization 0.9`, campaign request r16-memlog). The server aborted 33 s into serving with
`HSA_STATUS_ERROR_OUT_OF_RESOURCES ... Available Free mem : 0 MB` (kernel `ncclDevKernel_Generic_1`) during its 15th
step, a 16,384-token prefill, the allocator's reserved bytes having grown from 252 to 280 GiB. Kept, unchanged but for
the colour codes and the dump directory (shown as `/run/memory-watchdog/`): both ranks' `MemoryStatic:` lines, their
`MemoryStep:` lines of steps 1, 2 and 8-15 (the climb to the abort), and their first and last `MemoryWatchdog: dump`
lines (n=1 and n=8). Rank 0's static record has the memory summary's `weights` (only attention-TP rank 0 logs the
summary), rank 1's none. Read by `test_batch_log.py`'s memory tests.
