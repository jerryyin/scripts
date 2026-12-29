# numerics/ — numeric comparison and test-data generation

Comparing two numeric buffers and manufacturing inputs to feed them. These tools report
**magnitudes**; deciding whether a difference is acceptable is the caller's job, because
the same number means different things for different kernels.

```
numerics/
├── README.md           # this file
├── compare.py          # compare two binary buffers, configurable dtype and threshold
├── distinct_hashes.py  # count distinct hashes over N runs: did every run produce the
│                       #   same bytes? Pure standard library, no device, no numpy
├── genRandInput.py     # generate random binary inputs of a given shape/dtype, or a
│                       #   buffer of special values; also dumps
├── range_compare.py    # repeated measurements: median [min,max] per group, and ratios
│                       #   between configurations with a range-overlap verdict;
│                       #   bootstrap interval of a ratio of medians over repetitions
├── sensitivity_classify.py  # does a difference matter, and which of two arms is wrong
└── ulp_magnitudes.py   # bfloat16 difference in ULPs, absolute and relative; no verdict
```

`compare.py`, `genRandInput.py` and `ulp_magnitudes.py` require `numpy`.
`distinct_hashes.py` and `sensitivity_classify.py` are standard library only, so they run
wherever the outputs landed — the latter will use torch or numpy arrays if you hand them
to it, but needs neither.

**Which one to reach for.** `compare.py` when you already know the tolerance you accept.
`ulp_magnitudes.py` when you want the magnitude of a difference with no verdict attached.
`sensitivity_classify.py` when you need to know whether a difference matters.
`distinct_hashes.py` when the question is not "is it right" but "is it the same every
time". `range_compare.py` when the numbers are repeated measurements (throughput, latency) of
several configurations and the question is which is faster.

## Files

- `range_compare.py` — standard library only. `summarize` groups rows of CSV, JSON or JSON-lines (`.jsonl`, one row a line; not with `--rows-field`) tables by
  key columns (a JSON object holding no list of objects is one row, `ONE_ROW_RULE`, such as
  `vllm/amd-kernels/amd_kernels_bench.py --out` of one case) and writes `<metric>_median/_min/_max/_n` (dotted names reach into nested JSON; a key
  holding dots, such as EvalScope's `Spec. Accept Rate` in `summary.Spec. Accept Rate`, is matched
  when splitting at every dot finds nothing;
  `--where NAME~REGEX` filters); `--product NAME=A*B` (repeatable) adds a derived metric `NAME`,
  the per-row product of fields `A` and `B` (for example requests/s x average output tokens = output
  tokens/s), summarized after the `--metric` columns, not counted in a row where a factor is
  missing or not a number, and refused when `NAME` is already a key, metric, other `--product` or
  input field. A metric field holding a list of numbers (a run's samples) counts each element as one value.
  EvalScope's `summary.Avg Decoded Tok/Iter` is not speculative acceptance and TPOT x it is not a decode
  step: under streaming it counts output tokens per received stream chunk, and a chunk can carry several
  decode steps (21-133 with DSpark 5, whose steps hold at most 6 tokens, against a server acceptance of
  5.12-5.38 in dsv41-mi355-c64-384 round 14's r14-perf-ep4). The server's acceptance per request is
  `tokenspeed/serving/e2e_decompose.py --accept-split`'s.
  `--list-sum NAME=LIST:VALUE[:FIELD~REGEX]` (repeatable) adds a metric `NAME`, per row the sum of `VALUE` over
  the elements of the row's list `LIST` whose `FIELD` matches `REGEX` (none counted when no element does), and
  `--drop-above VALUE` leaves out every value of a `--metric` above `VALUE` (a sample stalled by something outside
  the measured work, such as a device-wide queue eviction; not the `--product` or `--list-sum` values) and writes
  `<metric>_dropped`, their count per group (a `--weighted-sum` group: its terms' counts added).
  `pivot CMP.json --value LABEL [--split REGEX] [--axes TEXT] [--value-name TEXT] [--metric M]` lays out
  `compare --format json` rows as Markdown grids, one per group of a (group, row, column) key (the key's three
  fields or `--split`'s three regex groups), each cell `LABEL`'s median and every ratio of medians (`!` when
  'higher'), a last column each ratio's largest over the row, then each ratio's verdict counts and range per
  group (test `test_pivot_grids_of_a_compare`).
  `--weighted-sum NAME=KEY_REGEX*COUNT` (repeatable; the terms of one `NAME` add up; a one-column `--key`) appends
  a group `NAME` whose every metric is the sum of `COUNT` x that metric of the one group `KEY_REGEX` matches
  (medians, mins and maxes each summed; `_n` the smallest), refusing a regex that matches no group or several.
  Together they read a `tokenspeed_kernel.benchmark.ci` result (TokenSpeed's kernel benchmark harness, `cases`
  with `id`, `result.samples_us` and the Proton `profile.kernels` with `name` and `device_time_us.p50`; under a
  lease, run the harness with `GPU_JOB_ROCR_VISIBLE=1`, as Proton refuses `HIP_VISIBLE_DEVICES`): per case
  the harness samples and one kernel's device p50, and a decode step's calls of several cases as one row; two
  such summaries are compared case by case and per step with `compare --ratio head/base`. `compare` joins such summary tables on their keys and, for each
  `--ratio A/B`, prints the ratio of medians, its conservative bounds `[A_min/B_max, A_max/B_min]`
  (`--bounds`) and `higher`/`lower` only when the two [min,max] ranges are disjoint, else
  `overlap`. `LABEL=a.csv+b.csv` (or `--pool` for one table) pools several rows of a key; otherwise a table with
  two rows for one key is refused. `--alias`, `--where`,
  `--key-divide` and `--scale` align tables whose keys differ (for example per-rank batch and
  per-GPU throughput across rank counts). `--metric` repeats: one table per metric in the given
  order, each under a `### <metric>` heading (`--format json`: one object keyed by metric name);
  a single `--metric` prints the bare table (JSON: the row list). `--consensus NAME=A/B,C/D`
  (repeatable; each name a `--ratio`) appends a column `NAME` with the verdict those ratios share:
  `higher` or `lower` when every one present in the row says so, `no verdict` when any says
  `overlap` or they differ (one overlap among disjoint ratios is `no verdict`), `-` when none is
  present; a ratio whose table lacks the row's key is left out (JSON: `consensus.NAME` =
  `{verdict, n}`, `n` the ratios present). Use it to compare layouts by the pooled ratio and every
  start-pair ratio at once. Without it the output is unchanged. `--ratio-of NAME=A/B:C/D` (repeatable) appends
  the ratio of two `--ratio` columns, (A/B)/(C/D) (a change's carry-over from one baseline to another), with bounds
  `[lo1/hi2, hi1/lo2]` and `higher`/`lower` only when they exclude 1; `--spread NAME=A/B,C/D` appends the largest
  \|r - 1\| over those ratios (each configuration's second run against its first) and marks every other ratio
  `even` when \|r - 1\| <= 2 x that spread, else `apart` (`EVEN_RULE`; test
  `test_ratio_of_and_spread_mark_even_and_apart`). A `--ratio-of` may name an earlier `--ratio-of` (a carry-over
  factor's second run over its first); `--even-by NAME=S` (repeatable) judges the ratio NAME by its own spread S
  instead, `even` when \|NAME - 1\| <= 2 x \|S - 1\| (`OWN_EVEN_RULE`; JSON `own_spread`), e.g. S = NAME's
  second pass over its first (test `test_even_by_judges_a_ratio_by_its_own_spread_and_ratio_of_chains`). `fit` fits, per group of a
  summary's rows (`--group FIELD~REGEX`), the least-squares line of a metric's median against a
  number read from a field (`--x FIELD~REGEX`, e.g. a prefill chunk's start position in a case
  id): n, intercept, slope, r2, the largest residual and the line's value at each `--predict X`;
  a group with fewer than two distinct x is refused by name. For code to import, `fit_plane(points)` is the
  least-squares plane y = a + b x1 + c x2 over (x1, x2, y) points (None below 4 points or when singular), the fit
  of `tokenspeed/step-timing/kernel_components.py`'s `--pad-ladder` and `tokenspeed/petit-layer/petit_layer.py
  --stage-balance`. `bound` prints a pass line a script can check: per `--check NAME:A<=B*FACTOR`, whether group
  A's median of one `--metric` in a summary table (`TABLE+TABLE` pools several, e.g. one per repetition) is at most
  FACTOR times group B's, one `check NAME pass|fail: ...` line each, then `bound PASS` (exit 0) or
  `bound FAIL: K of N checks failed` (exit 1). Tests: `test_range_compare.py`.

  Over per-repetition tables (`load_reps`: one row per repetition, `{key: {repetition index:
  value}}`, read with the same `--rows-field`/`--where` as above) the module gives an interval of
  a ratio of medians for code to import: `bootstrap_ratio` (95 % percentile bootstrap, one
  `random.Random(seed)`, each resample draws the first side's then the second side's values with
  replacement, unpaired; percentiles by linear interpolation) and `bootstrap_ratio_paired`
  (repetition indices drawn jointly). Both refuse fewer than `MIN_REPETITIONS` (5) values a side,
  since with few values the interval is decided by the extremes (at n = 1 it is the point ratio,
  at n = 3 its lower bound is min/max), and a 0 in the denominator. `interval_verdict` reads an
  interval as `higher` (above 1), `lower` (below 1) or `no verdict`; `combine_flags` turns a
  verdict and a list of flags into a run word (`flagged` when any flag is raised, `incomplete`
  when one is missing, else the verdict) and `final_word` applies one re-run to a flagged run.
  `tokenspeed/serving/decide.py` is a serving comparison built from them.

  ```bash
  python3 range_compare.py summarize benchmark.json --rows-field results --key c \
      --metric summary.TPOT --product "out=summary.Req Throughput (req/s)*summary.Avg Output Tokens"
  python3 range_compare.py compare --key L,B --metric system_tok_s --bounds \
      --table EP4=ep4/summary.csv --table TP4=tp4/summary.csv --ratio EP4/TP4
  for s in base head; do   # tokenspeed_kernel.benchmark.ci results; a step of 2 + 18 + 20 attention calls
    python3 range_compare.py summarize $s.json --rows-field cases --key id --metric result.samples_us \
        --list-sum 'attn=profile.kernels:device_time_us.p50:name~^gluon_dsv41_selected_attention' \
        --weighted-sum 'step=rope_0$*2' --weighted-sum 'step=rope_2$*18' --weighted-sum 'step=rope_1$*20' > $s.csv
  done
  python3 range_compare.py compare --key id --metric attn --metric result.samples_us \
      --table base=base.csv --table head=head.csv --ratio head/base --ratio-digits 3 --bounds
  python3 range_compare.py compare --key L,B --metric system_tok_s --bounds \
      --table EP4=ep4/pooled.csv --table TP4=tp4/pooled.csv \
      --table EP4s1=ep4/s1.csv --table TP4s1=tp4/s1.csv --table TP4s2=tp4/s2.csv \
      --ratio EP4/TP4 --ratio EP4s1/TP4s1 --ratio EP4s1/TP4s2 \
      --consensus consensus=EP4/TP4,EP4s1/TP4s1,EP4s1/TP4s2
  ```

- `genRandInput.py` — writes a random binary buffer of a given shape and dtype, and with
  `--dump` prints an existing one in readable form. With `--special` it writes the values
  that uniform random data will never produce: both zeros, NaN, both infinities, the
  smallest denormal, the largest finite value, and the two neighbours of 1.0. Either a
  buffer made entirely of them, or a random buffer with them sprinkled in.

  ```bash
  python3 genRandInput.py 2x235x363x224xbf16.bin --shape 2x235x363x224 --dtype bf16
  python3 genRandInput.py input.bin --shape 1x2x3 --dtype bf16 --dump
  python3 genRandInput.py --shape 1x256 --dtype bf16 --special
  python3 genRandInput.py --shape 1x4096 --dtype f32 --special --special-fraction 0.01
  ```

- `distinct_hashes.py` — SHA-256 over the outputs of N runs of the same computation, and
  a count of how many distinct hashes came back. One means every run produced the same
  bytes; more than one means the computation returned different bytes from identical
  bytes, and the grouping shows which runs agreed with which. It reports counts and never
  a rate, and the count means nothing unless identical input was re-supplied before every
  run. Run it with `--selftest` for its self-test.

  ```bash
  python3 distinct_hashes.py outputs/ --pattern 'run*.bin' --expect-runs 20
  ```

  The same judgement is also implemented in C++ by
  `../llvm/amdgpu-repro/driver/replay.cpp`, which hashes a device buffer in-process
  because writing ~10 MB per run to disk for 120 runs just to hash it is not worth doing.
  Neither copy can be deleted, so `test_determinism_rule_agreement.py` checks that the
  two have not drifted apart in meaning — which a pre-commit hook cannot see. Its hash
  lines are byte-identical to the driver's, and `--driver-format LABEL` adds the driver's
  summary line so `summarize_replay_ab.py` reduces a file-based run and a device run
  through one parser.

- `sensitivity_classify.py` — the arbiter, and the one file here that issues a verdict.
  Where `ulp_magnitudes.py` reports how far apart two buffers are and refuses to judge,
  this one judges: it classifies each differing element as **sensitive** (a perturbation
  of the derived size reaches the stored bfloat16 word) or **saturated** (clamping and
  output rounding destroy it first), and when two arms disagree it names which one an
  independent reference sides with — or refuses to name one, when the reference disagrees
  with both arms widely enough that the likeliest explanation is that the reference itself
  is indexed wrong. Contains no device code by design. Run it directly for its self-test.

  Its defaults are documented but not universal: the minimum plausible reference agreement
  (0.5) came from one study rather than from a law, and the perturbation size is derived
  from the reduction length rather than chosen, so that no threshold is picked after the
  numbers are visible.

- `compare.py` — compares two binary outputs with a configurable dtype and threshold.
  The quick pass/fail for "did this change break the kernel".

- `ulp_magnitudes.py` — the careful one. Reports how far apart two bfloat16 buffers are and
  **deliberately makes no pass/fail judgement**: no threshold, no criterion under which a
  difference stops counting. Run it directly for its self-test.

## Why ULP is the right primary unit for bf16 against bf16

Two bfloat16 words that differ at all differ by **at least one unit in the last place**, by
construction, because both sides are bfloat16. There is no sub-ULP case. So an absolute or
relative difference between two bf16 buffers is a magnitude-scaled restatement of something
the bit patterns already say exactly — and it distorts, because it makes a rounding-boundary
difference at a large value look bigger than a structural error at a small one. The ULP
distance does not do that.

Against a **higher-precision reference** the situation reverses: the reference is computed
on a finer grid, the sub-ULP case is real, and absolute and relative differences carry
information a bit-pattern distance cannot. So `compare_against_reference()` reports all
three and `compare_words()` treats ULP as primary.

The one non-obvious mechanic: bfloat16 is sign-magnitude, so subtracting raw bit patterns is
nonsense across zero — `0x8001` and `0x0001` are two representable steps apart but their raw
patterns differ by 32768. Each pattern is mapped to a signed **ordinal** first (positives to
`+bits`, negatives to `-(bits without the sign bit)`), which makes the distance the number
of representable values between them. Both zeros map to 0, so their distance is 0 and not 1.

NaN and infinity have no position in that ordering. They are counted structurally and
**excluded** from the ULP distribution rather than given a fabricated distance, and every
record states how many positions were excluded — a field that is absent must never look like
a field that was measured and came out empty.

## Measure the instrument's floor before you believe a disagreement

Before trusting a comparison that reports a disagreement, find out what it reports **when
there is nothing for it to find**. A floor measurement is a run in which a disagreement
*cannot be produced by the program under test*. Without one, a repeat of the same build that
disagrees is ambiguous: either the comparison invented the difference or the program genuinely
returned different bytes, and nothing in the result distinguishes those.

The instrument is a chain, and each link is bounded by the cheapest method that can bound it:

1. **The comparison itself.** Deterministic code over two byte strings cannot report a
   disagreement between identical bytes. Settle that by reading the code — it costs nothing
   and needs no run. It is an *inspection*, not a floor, and it must never be cited as one: it
   says nothing about the links on either side of it.
2. **The capture path — this is the floor proper.** Run the program **exactly once**, then read
   its output buffer back repeatedly without launching anything in between, saving each read.
   Hash the saved reads with `distinct_hashes.py`. Nothing wrote to that buffer between the
   first read and the last, so a second distinct hash has no source but the copy and the
   comparison. Record the evidence that nothing wrote to it rather than asserting it.
3. **The full loop, which is not a floor.** Run the program N times with byte-identical input
   re-supplied before each one, and count distinct hashes again. That count bounds the *sum* of
   what the capture path contributes and what the program varies by on its own. It cannot
   separate them, so do not describe it as a property of the program alone.

Hold everything identical on both sides except the one thing under test — same build, same
input bytes, same buffer pre-fill, same machine since the same boot. "The detector read zero,
so it cannot have mattered" is an argument, not a control.

Only once step 2 comes back with one distinct hash does a disagreement from `compare.py`, or a
nonzero distance from `ulp_magnitudes.py`, belong to the program. If it comes back with more
than one, the harness is what you are measuring and fixing it comes first. Report the floor
**beside** the finding and in the same unit — a count of distinct hashes over a stated number
of captures. Do not subtract it from the finding, and do not turn either into a rate.
