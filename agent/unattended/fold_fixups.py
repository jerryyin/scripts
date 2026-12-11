#!/usr/bin/env python3
"""Fold a campaign branch's fixup! commits into their targets at a round boundary, and prove the fold.

fold_fixups.py seq-editor TODO
    GIT_SEQUENCE_EDITOR for `git rebase -i --autosquash BASE`: keeps git's autosquashed todo and, after
    every pick followed by fixup lines, inserts an exec line running this file's carry-trailers mode on the
    group's fixup SHAs, so the folded commit keeps the trailers of its fixups (git's fixup drops the fixup's
    message). When the group holds an amend! commit (git's `fixup -C` line) the pick's own SHA comes first, so
    the target's trailers survive the amend's message too.
fold_fixups.py carry-trailers SHA [SHA]
    Amend HEAD's message (author and tree kept): append each trailer line of the SHAs' messages
    (`git interpret-trailers --parse`, plus the lines starting "(cherry picked from commit") that HEAD's
    message does not hold yet, in order. One or more SHAs.
fold_fixups.py check REPO BASE OLD NEW
    Prove a fold of BASE..OLD into BASE..NEW and print a Markdown map. Checks: NEW's tree equals OLD's;
    no commit of BASE..NEW has a subject starting with "fixup!" or "amend!"; every one has a Campaign-Request
    trailer; no merges; the non-fixup commits of BASE..OLD map one to one, in order, to BASE..NEW by subject; every
    new commit's message starts with its old commit's, or, when amend! commits folded into it, with the last
    amend's message after its first line (leading blank lines aside); every
    trailer line of an old commit (and of the fixups folded into it) is in its new commit's message. A new commit
    whose tree differs from its old commit's, or that has fixups moved before it, must differ from its old commit by
    exactly the net added and removed lines of those fixups (a line one fixup adds and a later one removes cancels;
    blank lines aside), so a fold that drops, adds or misplaces a real line fails even when the final trees match.
    Each map row names the old commits (fixups included) whose tree equals the new commit's. Also counts the
    messages byte-equal to the old commit's and the authors (name, e-mail, raw date) kept, and when NEW is the
    REPO's HEAD, fails on a dirty worktree or a rebase in progress. Exit 1 on any failure.
fold_fixups.py heads REPO BASE OLD NEW [SHA...]
    Map old heads (a measured head may be a fixup! commit) to the fold: for each SHA of BASE..OLD (default: every
    fixup! commit, and OLD), the new commit at its position (the new commit of the last non-fixup commit at or
    before it), whether its tree equals the old head's, and otherwise the files that differ and whether the
    difference is exactly the net lines of the later fixups moved before that position. Exit 1 if a SHA is not in
    BASE..OLD or a difference is more than those fixups.
fold_fixups.py fold REPO BASE
    The whole fold of REPO's current branch: refuse a dirty worktree or a rebase in progress, run
    `git rebase -i --autosquash BASE` with this file as the sequence editor (stops at a conflict, exit 1),
    then `check REPO BASE OLD HEAD` with OLD the branch's head before the rebase.
fold_fixups.py mark REPO BASE OLD BRANCH FIX=TARGET [FIX=TARGET...]
    Mark plain fix commits as fixups, for a fix committed without "fixup!": write a new branch BRANCH (refused
    when it exists, the current branch included; HEAD, the index and the worktree are not touched) holding
    BASE..OLD with each FIX's message reworded to "fixup! <TARGET's subject>", a blank line, then FIX's whole
    message (its subject kept in the body, its trailers last). Only messages change: every commit keeps its tree
    and its author and committer (name, e-mail, date), the commits before the first FIX keep their hashes, the
    later ones get new parents. Refused (exit 1, nothing written): a FIX or TARGET not in BASE..OLD, a merge in
    BASE..OLD, a FIX or TARGET that is already a fixup! or amend!, a FIX at or before its TARGET, a FIX named
    twice, and a TARGET whose subject the new fixup! subject would also match on another commit of BASE..OLD
    (targets). Prints the map (old commit, new commit, tree equal, subject) and the new branch's head; fold it
    with `fold` on a checkout of BRANCH.

A fixup! commit targets the commit whose subject is its own with every leading "fixup! " and "amend! " removed, or
starts with it (target_subject, targets), as git's autosquash places it. Tests: test_fold_fixups.py (a scratch
repository).

amend! commits carry a corrected message into the fold (git's own convention, `git commit --fixup=amend:TARGET`):
an amend! commit's message is "amend! <target subject>", a blank line, then the whole message the folded commit is
to have (subject included); its changes fold like a fixup's. The folded commit's message is the last amend!'s
message after its first line (git's `fixup -C`), then every trailer of the target and of its fixups and amends that
message does not hold, appended in order (carry-trailers). Write the target's trailers into the amend's message
(`--fixup=amend:` starts from the target's whole message) to keep their order. Everything else in this file treats
an amend! commit as a fixup! commit (is_fixup).
"""
import os, subprocess, sys

FIXUP = "fixup! "
AMEND = "amend! "


def is_fixup(subject):
    """Whether a subject is a fixup! or amend! commit's: both fold into their target."""
    return subject.startswith((FIXUP, AMEND))


def target_subject(subject):
    """The subject a fixup! (or amend!) commit targets: its own with every leading "fixup! " and "amend! " removed
    (a fixup of a fixup targets the same commit, as git's autosquash places it)."""
    while is_fixup(subject):
        subject = subject[len(AMEND if subject.startswith(AMEND) else FIXUP):]
    return subject


def amended_message(msg):
    """The message an amend! commit gives its target: its own after the first line, leading blank lines dropped
    (as git's fixup -C takes it)."""
    lines = msg.split("\n")[1:]
    while lines and not lines[0].strip():
        lines.pop(0)
    return "\n".join(lines)


def targets(fixup, commit):
    """Whether fixup (a commit dict) folds into commit: commit's subject is the fixup's target or starts with it
    (git's autosquash also matches a subject prefix)."""
    t = target_subject(fixup["s"])
    return commit["s"] == t or commit["s"].startswith(t)


def git(*a, repo=None, inp=None):
    cmd = ["git"] + (["-C", repo] if repo else []) + list(a)
    return subprocess.run(cmd, capture_output=True, text=True, check=True, input=inp).stdout


def trailers(msg, repo=None):
    lines = [l for l in git("interpret-trailers", "--parse", repo=repo, inp=msg).splitlines() if l.strip()]
    lines += [l.strip() for l in msg.splitlines() if l.strip().startswith("(cherry picked from commit ")]
    return lines


def seq_editor(todo):
    out, pending, pick, amend = [], [], [None], [False]
    lines = open(todo).read().splitlines()
    def flush():
        if pending:
            # an amend (fixup -C) replaces the target's message: carry the target's own trailers first
            shas = ([pick[0]] if amend[0] and pick[0] else []) + pending
            out.append("exec " + " ".join([sys.executable, os.path.abspath(__file__), "carry-trailers"] +
                                          [git("rev-parse", s).strip() for s in shas]))
            pending.clear()
        amend[0] = False
    for l in lines:
        w = l.split()
        if w and w[0] in ("fixup", "f") and len(w) > 1:
            sha = w[2] if w[1].startswith("-") else w[1]
            amend[0] = amend[0] or w[1] in ("-C", "-c")
            out.append(l); pending.append(sha); continue
        if w and not l.startswith("#"):
            flush()
            pick[0] = w[1] if w[0] in ("pick", "p") and len(w) > 1 else None
        out.append(l)
    flush()
    open(todo, "w").write("\n".join(out) + "\n")


def carry_trailers(shas):
    msg = git("log", "-1", "--format=%B", "HEAD").rstrip("\n")
    have = set(l.strip() for l in msg.splitlines())
    add = []
    for s in shas:
        for t in trailers(git("log", "-1", "--format=%B", s)):
            if t not in have and t not in add:
                add.append(t)
    if add:
        # append to HEAD's trailer block; a message without one gets a new block after a blank line
        sep = "\n" if trailers(msg) else "\n\n"
        subprocess.run(["git", "commit", "-q", "--amend", "--no-verify", "--allow-empty", "--cleanup=verbatim",
                        "-F", "-"], input=msg + sep + "\n".join(add) + "\n", text=True, check=True)
    print(f"carry-trailers: {len(add)} line(s) added: {add}")


def commits(repo, base, head):
    out = []
    for line in git("log", "--reverse", "--format=%H %T %P%x00%s%x00%B%x01", f"{base}..{head}", repo=repo).split("\x01"):
        line = line.lstrip("\n")
        if not line:
            continue
        ids, subj, body = line.split("\x00", 2)
        h, t, *parents = ids.split()
        out.append({"h": h, "t": t, "parents": parents, "s": subj, "b": body})
    return out


def changed_lines(repo, a, b):
    """The multiset of added and removed lines (with their file) of a..b, no context, no line numbers."""
    out, f = {}, None
    for l in git("diff", "-U0", "--no-color", a, b, repo=repo).splitlines():
        if l.startswith("+++ ") or l.startswith("--- "):
            f = l[6:] if l.startswith("+++ b/") else f
            continue
        if l[:1] in "+-" and not l.startswith(("+++", "---")):
            k = (f, l)
            out[k] = out.get(k, 0) + 1
    return out


def net(d):
    """A changed-lines multiset reduced to its net effect per (file, line text): added count minus removed count,
    zeros dropped. A line one moved fixup adds and a later one removes (or removes and re-adds) cancels, as it does
    in the folded commit's diff."""
    out = {}
    for (f, l), v in d.items():
        k = (f, l[1:])
        out[k] = out.get(k, 0) + (v if l[:1] == "+" else -v)
    return {k: v for k, v in out.items() if v}


def split(oc):
    """BASE..OLD's commits as (kept, fix): the non-fixup commits and the fixup! commits, each in order."""
    return [c for c in oc if not is_fixup(c["s"])], [c for c in oc if is_fixup(c["s"])]


def moved_fixups(oc, kept, fix, i):
    """The fixups after position i of OLD whose target is at or before it: a fold moves them before i."""
    return [f for f in fix if oc.index(f) > i and any(targets(f, k) and oc.index(k) <= i for k in kept)]


def fixup_lines(repo, moved):
    """The changed-lines multiset of the moved fixups together."""
    want = {}
    for f in moved:
        for k, v in changed_lines(repo, f["h"] + "^", f["h"]).items():
            want[k] = want.get(k, 0) + v
    return want


def nonblank(d):
    """A changed-lines multiset without its blank added or removed lines."""
    return {k: v for k, v in d.items() if k[1].strip() not in ("+", "-")}


def rebasing(repo):
    return any(os.path.isdir(git("rev-parse", "--path-format=absolute", "--git-path", p, repo=repo).strip())
               for p in ("rebase-merge", "rebase-apply"))


def check(repo, base, old, new):
    fail = []
    ot, nt = (git("rev-parse", f"{x}^{{tree}}", repo=repo).strip() for x in (old, new))
    if ot != nt:
        fail.append(f"tree of NEW {nt} != tree of OLD {ot}")
    oc, nc = commits(repo, base, old), commits(repo, base, new)
    for c in nc:
        if is_fixup(c["s"]):
            fail.append(f"fixup! left: {c['h']}")
        if not any(t.startswith("Campaign-Request:") for t in trailers(c["b"], repo)):
            fail.append(f"no Campaign-Request trailer: {c['h']}")
        if len(c["parents"]) != 1:
            fail.append(f"merge or root: {c['h']}")
    kept, fix = split(oc)
    if len(kept) != len(nc):
        fail.append(f"{len(kept)} non-fixup old commits, {len(nc)} new commits")
    rows = []
    for o, n in zip(kept, nc):
        if o["s"] != n["s"]:
            fail.append(f"order: old {o['h']} '{o['s']}' vs new {n['h']} '{n['s']}'")
        folded = [f for f in fix if targets(f, o)]
        need = trailers(o["b"], repo) + [t for f in folded for t in trailers(f["b"], repo)]
        have = set(l.strip() for l in n["b"].splitlines())
        miss = [t for t in need if t not in have]
        if miss:
            fail.append(f"{n['h']}: trailers missing {miss}")
        amends = [f for f in folded if f["s"].startswith(AMEND)]
        source = amends[-1] if amends else o
        body_o = (amended_message(source["b"]) if amends else o["b"]).rstrip("\n").splitlines()
        if n["b"].rstrip("\n").splitlines()[:len(body_o)] != body_o:
            fail.append(f"{n['h']}: message does not start with " + (
                f"amend! {source['h']}'s message after its first line" if amends else f"old {o['h']}'s message"))
        same = ", ".join(f"`{c['h']}`" for c in oc if c["t"] == n["t"]) or "none"
        # the new commit holds every fixup whose target is it or before it and that came after it in OLD
        # (its own folded fixups included): its tree must differ from the old commit's by exactly those, also when
        # the trees are equal (a fold that left those fixups out, or put their lines in a later commit)
        moved = moved_fixups(oc, kept, fix, oc.index(o))
        if o["t"] != n["t"] or moved:
            want = fixup_lines(repo, moved)
            got = changed_lines(repo, o["h"], n["h"])
            ok = net(nonblank(got)) == net(nonblank(want))
            same += f"; vs `{o['h']}`: {'equal to' if ok else 'NOT'} moved fixups " + (
                ", ".join(f"`{f['h']}`" for f in moved) or "(none)") + (
                "" if got == want else " (net lines, blank lines aside)")
            if not ok:
                fail.append(f"{n['h']}: differs from {o['h']} by other than the moved fixups' net lines")
        rows.append(f"| `{o['h']}` | `{n['h']}` | {same} | " + (", ".join(f"`{f['h']}`" for f in folded) or "-")
                    + f" | {o['s'][:80].replace('|', '/')} |")
    for f in fix:
        if not any(targets(f, o) for o in kept):
            fail.append(f"fixup {f['h']} has no target above the base")
    author = lambda h: git("log", "-1", "--date=raw", "--format=%an%x00%ae%x00%ad", h, repo=repo)
    same_msg = sum(o["b"] == n["b"] for o, n in zip(kept, nc))
    same_author = sum(author(o["h"]) == author(n["h"]) for o, n in zip(kept, nc))
    if same_author != len(nc):
        fail.append(f"authors kept {same_author} of {len(nc)}")
    unchanged = len({c["h"] for c in oc} & {c["h"] for c in nc})
    print(f"repo {repo}: base {base}, old {old}, new {new}")
    print(f"tree old {ot}, tree new {nt}: {'equal' if ot == nt else 'DIFFERENT'}")
    print(f"commits above base: old {len(oc)} ({len(fix)} fixup!), new {len(nc)}, of them unchanged {unchanged}")
    print(f"messages byte-equal to the old commit's: {same_msg} of {len(nc)}; author name, e-mail, raw date kept: "
          f"{same_author} of {len(nc)}")
    if git("rev-parse", new, repo=repo) == git("rev-parse", "HEAD", repo=repo):
        dirty = len(git("status", "--porcelain", repo=repo).splitlines())
        busy = rebasing(repo)
        print(f"worktree: {dirty} status --porcelain line(s), rebase in progress: {'yes' if busy else 'no'}")
        if dirty or busy:
            fail.append("worktree dirty or rebase in progress")
    print("\n| old commit | new commit | old commit(s) with the new commit's tree | fixups folded in | subject |\n|---|---|---|---|---|")
    print("\n".join(rows))
    print("\n" + ("FAIL:\n  " + "\n  ".join(fail) if fail else "check: PASS"))
    return 1 if fail else 0


def heads(repo, base, old, new, shas):
    oc, nc = commits(repo, base, old), commits(repo, base, new)
    kept, fix = split(oc)
    if len(kept) != len(nc):
        print(f"heads: {len(kept)} non-fixup old commits, {len(nc)} new commits; run check first")
        return 1
    newof = {k["h"]: n for k, n in zip(kept, nc)}
    full = [git("rev-parse", s, repo=repo).strip() for s in shas] or [f["h"] for f in fix] + [oc[-1]["h"]]
    full = list(dict.fromkeys(full))
    bad = 0
    print("| old head | new commit at its position | tree | differing files | difference |\n|---|---|---|---|---|")
    for h in full:
        idx = [j for j, c in enumerate(oc) if c["h"] == h]
        if not idx:
            print(f"| `{h}` | not in BASE..OLD | | | |"); bad += 1; continue
        i = idx[0]
        k = [c for c in oc[:i + 1] if not is_fixup(c["s"])]
        if not k:
            print(f"| `{h}` | no non-fixup commit at or before it | | | |"); bad += 1; continue
        n = newof[k[-1]["h"]]
        if n["t"] == oc[i]["t"]:
            print(f"| `{h}` | `{n['h']}` | equal | - | - |"); continue
        moved = moved_fixups(oc, kept, fix, i)
        ok = net(nonblank(changed_lines(repo, h, n["h"]))) == net(nonblank(fixup_lines(repo, moved)))
        bad += not ok
        files = ", ".join(f"`{x}`" for x in git("diff", "--name-only", h, n["h"], repo=repo).split())
        print(f"| `{h}` | `{n['h']}` | differs | {files} | " + ("exactly" if ok else "NOT only") + " the moved fixups "
              + ", ".join(f"`{f['h']}`" for f in moved) + " |")
    return 1 if bad else 0


def fold(repo, base):
    if git("status", "--porcelain", repo=repo).strip():
        sys.exit(f"fold: {repo} has uncommitted changes")
    if rebasing(repo):
        sys.exit(f"fold: {repo} has a rebase in progress")
    old = git("rev-parse", "HEAD", repo=repo).strip()
    print(f"fold: {repo} old head {old}", flush=True)
    editor = f"{sys.executable} {os.path.abspath(__file__)} seq-editor"
    r = subprocess.run(["git", "-C", repo, "-c", f"sequence.editor={editor}", "rebase", "-i", "--autosquash", base],
                       env=dict(os.environ, GIT_EDITOR=":"))
    if r.returncode:
        print(f"fold: rebase stopped (exit {r.returncode}); resolve with the fixup's own lines, then "
              f"`git rebase --continue` and `check {repo} {base} {old} HEAD`", file=sys.stderr)
        return 1
    return check(repo, base, old, "HEAD")


def mark(repo, base, old, branch, pairs):
    def refuse(why):
        print(f"mark: {why}; nothing written", file=sys.stderr)
        return 1
    if subprocess.run(["git", "-C", repo, "check-ref-format", "--branch", branch], capture_output=True).returncode:
        return refuse(f"{branch!r} is not a branch name")
    if subprocess.run(["git", "-C", repo, "rev-parse", "--verify", "-q", f"refs/heads/{branch}"],
                      capture_output=True).returncode == 0:
        return refuse(f"branch {branch} exists (mark writes a new branch, never an existing or the current one)")
    oc = commits(repo, base, old)
    pos = {c["h"]: i for i, c in enumerate(oc)}
    if any(len(c["parents"]) != 1 for c in oc):
        return refuse("BASE..OLD holds a merge")
    rew = {}
    for pair in pairs:
        fix, sep, target = pair.partition("=")
        if not sep or not fix or not target:
            return refuse(f"{pair!r} is not FIX=TARGET")
        r = [subprocess.run(["git", "-C", repo, "rev-parse", "--verify", "-q", f"{x}^{{commit}}"], capture_output=True,
                            text=True).stdout.strip() for x in (fix, target)]
        for name, h in zip((fix, target), r):
            if h not in pos:
                return refuse(f"{name} is not a commit of {base}..{old}")
        f, t = (oc[pos[h]] for h in r)
        if is_fixup(f["s"]) or is_fixup(t["s"]):
            return refuse(f"{f['h'] if is_fixup(f['s']) else t['h']} is already a fixup! or amend! commit")
        if pos[f["h"]] <= pos[t["h"]]:
            return refuse(f"fix {f['h']} is not after its target {t['h']}")
        if f["h"] in rew:
            return refuse(f"fix {f['h']} named twice")
        rew[f["h"]] = (t, "fixup! " + t["s"])
    for h, (t, subject) in rew.items():
        hit = [c["h"] for c in oc if c["h"] not in rew and not is_fixup(c["s"]) and targets({"s": subject}, c)]
        if hit != [t["h"]]:
            return refuse(f"'{subject}' would target {', '.join(hit)}, not only {t['h']}")
    first = min(pos[h] for h in rew)
    parent = oc[first - 1]["h"] if first else git("rev-parse", f"{oc[0]['h']}^", repo=repo).strip()
    rows, new_head = [], parent
    for i, c in enumerate(oc):
        if i < first:
            new_head = c["h"]
            rows.append((c, c["h"], c["s"]))
            continue
        msg = (rew[c["h"]][1] + "\n\n" + c["b"]) if c["h"] in rew else c["b"]
        who = git("log", "-1", "--date=raw", "--format=%an%x00%ae%x00%ad%x00%cn%x00%ce%x00%cd", c["h"], repo=repo)
        an, ae, ad, cn, ce, cd = who.rstrip("\n").split("\x00")
        env = dict(os.environ, GIT_AUTHOR_NAME=an, GIT_AUTHOR_EMAIL=ae, GIT_AUTHOR_DATE=ad, GIT_COMMITTER_NAME=cn,
                   GIT_COMMITTER_EMAIL=ce, GIT_COMMITTER_DATE=cd)
        new_head = subprocess.run(["git", "-C", repo, "commit-tree", c["t"], "-p", new_head, "-F", "-"], input=msg,
                                  text=True, capture_output=True, check=True, env=env).stdout.strip()
        rows.append((c, new_head, msg.split("\n", 1)[0]))
    nc = commits(repo, base, new_head)
    bad = [c["h"] for c, n in zip(oc, nc) if c["t"] != n["t"]] + ([] if len(nc) == len(oc) else ["count"])
    if bad:
        return refuse(f"the reworded commits' trees differ ({bad}); not writing {branch}")
    git("branch", branch, new_head, repo=repo)
    print(f"mark: branch {branch} at {new_head} (old {git('rev-parse', old, repo=repo).strip()}), "
          f"{len(rew)} commit(s) marked, {len(oc) - first} rewritten, {first} kept")
    print("\n| old commit | new commit | tree | subject |\n|---|---|---|---|")
    for c, n, subject in rows:
        shown = subject if subject == c["s"] else f"{c['s']} -> {subject}"
        print(f"| `{c['h']}` | `{n}` | equal | {shown[:160].replace('|', '/')} |")
    return 0


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["seq-editor"] and len(a) == 2:
        seq_editor(a[1])
    elif a[:1] == ["carry-trailers"] and len(a) > 1:
        carry_trailers(a[1:])
    elif a[:1] == ["check"] and len(a) == 5:
        sys.exit(check(*a[1:]))
    elif a[:1] == ["heads"] and len(a) >= 5:
        sys.exit(heads(a[1], a[2], a[3], a[4], a[5:]))
    elif a[:1] == ["fold"] and len(a) == 3:
        sys.exit(fold(*a[1:]))
    elif a[:1] == ["mark"] and len(a) >= 6:
        sys.exit(mark(a[1], a[2], a[3], a[4], a[5:]))
    else:
        sys.exit(__doc__)
