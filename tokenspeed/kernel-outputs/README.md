# tokenspeed/kernel-outputs/ — TokenSpeed kernel outputs for cross-tree byte comparison

A kernel change that should not change numbers (a bound lifted, an address widened) is shown by the same
seeded inputs giving the same output bytes on the tree before and after it. The tools here write one
kernel's outputs on one TokenSpeed tree; the comparison is the generic `numerics/compare.py --dtype bf16
--threshold 0` (or the SHA-256 each line prints). TokenSpeed's own tests and kernel benchmarks own the
kernel's correctness and timing inside one tree; these compare two trees.

| File | Role |
| --- | --- |
| `dsv41_prefill_outputs.py` | GPU (under the lease): seeded gfx950 DeepSeek V4.1 dense-prefill calls (`tokenspeed_kernel.ops.attention.dsv41.dense_prefill`, the kernel TokenSpeed selects) per case `TOKENS:HEADS:WIDTH` or `draft:REQUESTS:HEADS`, the BF16 output bytes to `<out-dir>/<case>.bin` and a line per case (case, selected kernel, elements, SHA-256); `--check` adds non-finite count and the largest difference from TokenSpeed's torch reference on rows across q's 2 GiB and 2**31-element offsets. Usage and input recipe in its docstring |
| `test_dsv41_prefill_outputs.py` | Device-free tests: case parsing, file names, the `--check` rows, arguments, and that nothing imports TokenSpeed before the run |

```bash
# per tree, inside the lease; TREE's packages first on PYTHONPATH
PYTHONPATH=$TREE/tokenspeed-kernel/python:$TREE/tokenspeed-kernel-amd/python \
    python3 tokenspeed/kernel-outputs/dsv41_prefill_outputs.py --out-dir out-$NAME --check 8192:64:640 draft:128:64
python3 numerics/compare.py --dtype bf16 --threshold 0 out-base/8192_64_640.bin out-head/8192_64_640.bin
```
