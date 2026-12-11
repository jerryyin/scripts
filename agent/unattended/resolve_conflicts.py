#!/usr/bin/env python3
"""resolve_conflicts.py FILE CHOICE [CHOICE...]: resolve the conflict blocks of FILE in order, one CHOICE per block:
o (ours), t (theirs), ot (ours then theirs), to (theirs then ours). A diff3 block's base section ("||||||| ") is
dropped. Prints each block's choice and line counts, then rewrites FILE. Refuses (exit 2, FILE unchanged) a CHOICE
outside o/t/ot/to, a number of CHOICEs other than FILE's number of blocks, or a block without its end marker.

Tests: test_cherry_pick_glue.py. From r1-build2's resolve.py (dsv41-mi355-dep8-main-baseline round 0001).
"""
import sys

CHOICES = ("o", "t", "ot", "to")


def resolve(text, choices):
    """Return (resolved text, [(choice, ours lines, theirs lines)]) for text's conflict blocks; ValueError on a
    wrong number of choices or an unterminated block."""
    lines = text.split("\n")
    out, report, i, n = [], [], 0, 0
    while i < len(lines):
        l = lines[i]
        if l.startswith("<<<<<<< "):
            ours, theirs, base, cur = [], [], [], "o"
            i += 1
            while i < len(lines) and not lines[i].startswith(">>>>>>> "):
                if lines[i].startswith("||||||| "): cur = "b"
                elif lines[i] == "=======": cur = "t"
                else: {"o": ours, "t": theirs, "b": base}[cur].append(lines[i])
                i += 1
            if i == len(lines):
                raise ValueError(f"block {n + 1} has no '>>>>>>> ' end marker")
            if n >= len(choices):
                raise ValueError(f"more blocks than the {len(choices)} choices given")
            c = choices[n]; n += 1
            out += {"o": ours, "t": theirs, "ot": ours + theirs, "to": theirs + ours}[c]
            report.append((c, len(ours), len(theirs)))
        else:
            out.append(l)
        i += 1
    if n != len(choices):
        raise ValueError(f"{n} blocks, {len(choices)} choices")
    return "\n".join(out), report


def main(argv):
    if len(argv) < 2:
        print(__doc__.split("\n\n")[0], file=sys.stderr)
        return 2
    path, choices = argv[0], argv[1:]
    bad = [c for c in choices if c not in CHOICES]
    if bad:
        print(f"resolve_conflicts.py: choices must be one of {', '.join(CHOICES)}: {bad}", file=sys.stderr)
        return 2
    with open(path) as f:
        text = f.read()
    try:
        resolved, report = resolve(text, choices)
    except ValueError as e:
        print(f"resolve_conflicts.py: {path}: {e}; nothing written", file=sys.stderr)
        return 2
    for k, (c, no, nt) in enumerate(report, 1):
        print(f"block {k}: {c} ({no} ours, {nt} theirs lines)")
    with open(path, "w") as f:
        f.write(resolved)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
