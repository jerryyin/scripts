#!/usr/bin/env python3
"""resolve.py FILE CHOICE [CHOICE]: resolve the conflict blocks of FILE in order; CHOICE per block is
o (ours), t (theirs), ot (ours then theirs), to (theirs then ours). Prints each block's choice."""
import re, sys
path, choices = sys.argv[1], sys.argv[2:]
lines = open(path).read().split("\n")
out, i, n = [], 0, 0
while i < len(lines):
    l = lines[i]
    if l.startswith("<<<<<<< "):
        ours, theirs, base, cur = [], [], [], "o"
        i += 1
        while not lines[i].startswith(">>>>>>> "):
            if lines[i].startswith("||||||| "): cur = "b"
            elif lines[i] == "=======": cur = "t"
            else: {"o": ours, "t": theirs, "b": base}[cur].append(lines[i])
            i += 1
        c = choices[n]; n += 1
        out += {"o": ours, "t": theirs, "ot": ours + theirs, "to": theirs + ours}[c]
        print(f"block {n}: {c} ({len(ours)} ours, {len(theirs)} theirs lines)")
    else:
        out.append(l)
    i += 1
assert n == len(choices), f"{n} blocks, {len(choices)} choices"
open(path, "w").write("\n".join(out))
