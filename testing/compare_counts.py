#!/usr/bin/env python3
"""compare_counts.py BASE.txt HEAD.txt: a base tree's and a head tree's per-file test outputs side by side.

The outputs are either runner's: testing/run_owner_tests.sh ("PATH: <the run's last line>") or
tokenspeed/cpu-tests/run_cpu_tests.sh ("[SWITCH] PATH: <summary>", CPU_TESTS_PER_FILE=1 or the default set). Each
line is keyed by its "[SWITCH] PATH" or "PATH"; its counts (passed, failed, skipped, errors, xfailed, deselected,
summed over a line's " | " parts), its subtest counts and its set of FAILED / ERROR node IDs are compared; a line
with no count (a bash test's "all passed" or "FAIL: ...", "no tests collected (pytest exit 5)") is compared by its
text. Durations (" in 1.23s", " in 61.20s (0:01:01)") are masked. Prints one Markdown row a key,
"| KEY | BASE | HEAD | same |" or "... | DIFFERENT |" (counts as passed/failed/skipped/errors and any "N sub-passed",
"N sub-failed"; a count-less line's masked text; "absent" for a side without the key), then
"N of M lines with the same counts and the same failing node IDs". Exit 0 when every line is the same, 1 otherwise,
2 on a usage error. Tests: test_compare_counts.py.
"""
import re
import sys

LINE = re.compile(r"^(?:\[(\S+)\] )?(.+?): (.*)$")
KINDS = ("passed", "failed", "skipped", "error", "xfailed", "deselected")
DURATION = re.compile(r" in [0-9.]+s( \([0-9:]+\))?")


def parse(path: str) -> dict:
    """{key: (counts, failing node IDs, subtests, masked text, any count)} of each runner line of PATH."""
    rows = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            m = LINE.match(line.rstrip("\n"))
            if not m:
                continue
            key = (f"[{m.group(1)}] " if m.group(1) else "") + m.group(2)
            body = m.group(3)
            counts = dict.fromkeys(KINDS, 0)
            found = re.findall(r"(\d+) (passed|failed|skipped|errors?|xfailed|deselected)", body)
            for n, k in found:
                counts["error" if k.startswith("error") else k] += int(n)
            nodes = sorted(set(re.findall(r"(?:FAILED|ERROR) (\S+)", body)))
            sub = " ".join(f"{n} sub-{k}" for n, k in re.findall(r"(\d+) subtests? (passed|failed)", body))
            rows[key] = (counts, nodes, sub, DURATION.sub("", body), bool(found))
    return rows


def show(row) -> str:
    if row is None:
        return "absent"
    counts, _, sub, text, counted = row
    if not counted:
        return text
    return "/".join(str(counts[k]) for k in ("passed", "failed", "skipped", "error")) + (f" {sub}" if sub else "")


def same(b, h) -> bool:
    if b is None or h is None or b[4] != h[4]:
        return False
    return b[:3] == h[:3] if b[4] else b[3] == h[3]


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__.splitlines()[0], file=sys.stderr)
        return 2
    base, head = parse(argv[0]), parse(argv[1])
    keys = sorted(set(base) | set(head))
    n = 0
    for key in keys:
        b, h = base.get(key), head.get(key)
        eq = same(b, h)
        n += eq
        print(f"| {key} | {show(b)} | {show(h)} | {'same' if eq else 'DIFFERENT'} |")
    print(f"{n} of {len(keys)} lines with the same counts and the same failing node IDs")
    return 0 if n == len(keys) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
