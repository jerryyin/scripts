#!/usr/bin/env python3
"""Map a source distribution (a maturin or setuptools sdist, `.tar.gz`) to the git commit it was built from.

For every commit in a range, compare the git blob id of each sdist file with the blob id
`git ls-tree -r <commit>` lists for the same repository path; no file contents are fetched
(works in a blob-less partial clone). The commit with the fewest differing files is the source.
A build backend that moves files needs `--remap` / `--remap-prefix`; `--explain COMMIT` classifies the
files that differ at one commit. Options, output and examples: the "Sdist to source commit" section of
tools/README.md (the one full statement; `--help` lists the options).
Prerequisites: Python 3.8+ standard library, `git` on PATH.
"""
import argparse, hashlib, subprocess, tarfile, sys
from multiprocessing import Pool

SKIP = {"PKG-INFO"}


def build_mapping(remap=(), remap_prefix=()):
    """-> (exact, prefix) dicts, sdist path -> repository path, from the `--remap` and `--remap-prefix` items."""
    exact, prefix = {}, {}
    for tag, items, into in (("--remap", remap, exact), ("--remap-prefix", remap_prefix, prefix)):
        for item in items:
            src, sep, dst = item.partition("=")
            if not sep or not src or not dst:
                raise SystemExit(f"{tag} wants SDIST=REPO, got {item!r}")
            into[src] = dst
    return exact, prefix


def repo_path(p, mapping):
    exact, prefix = mapping
    if p in exact: return exact[p]
    for src, dst in prefix.items():
        if p.startswith(src): return dst + p[len(src):]
    return p


def sdist_blobs(path, mapping, skip):
    out = {}
    with tarfile.open(path) as t:
        for m in t:
            if not m.isfile(): continue
            rel = m.name.split("/", 1)[1]
            if rel in skip: continue
            data = t.extractfile(m).read()
            out[repo_path(rel, mapping)] = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
    return out


def git(repo, *a):
    return subprocess.run(["git", "-C", repo, *a], check=True, capture_output=True).stdout


def tree_blobs(args):
    repo, commit, tops = args
    out = git(repo, "ls-tree", "-r", "-z", commit, "--", *tops).split(b"\0")
    d = {}
    for e in out:
        if not e: continue
        meta, name = e.split(b"\t", 1)
        d[name.decode()] = meta.split()[2].decode()
    return commit, d


def explain(a, sd, tops, mapping, skip):
    import collections, difflib, posixpath
    c = a.explain
    lines = git(a.repo, "ls-tree", "-r", "-z", c, "--", *tops).split(b"\0")
    tree = {}
    for e in lines:
        if e:
            meta, name = e.split(b"\t", 1); m, _, o = meta.decode().split(); tree[name.decode()] = (m, o)
    with tarfile.open(a.sdist) as t:
        content = {repo_path(m.name.split("/", 1)[1], mapping): m for m in t
                   if m.isfile() and m.name.split("/", 1)[1] not in skip}
        read = lambda p: t.extractfile(content[p]).read()
        sym_ok = sym_bad = missing = 0; text = []; extra_in_sdist = []
        for f, o in sorted(sd.items()):
            if f not in tree: missing += 1; extra_in_sdist.append(f); continue
            m, to = tree[f]
            if to == o: continue
            if m == "120000":
                tgt = posixpath.normpath(posixpath.join(posixpath.dirname(f), git(a.repo, "cat-file", "blob", to).decode().strip()))
                if tgt in tree and tree[tgt][1] == o: sym_ok += 1
                else: sym_bad += 1; print("SYMLINK UNRESOLVED", f, tgt)
            else: text.append(f)
        print(f"commit {c}: {len(sd)} sdist files; symlinks whose target content equals the sdist file: {sym_ok}; unresolved symlinks: {sym_bad}; sdist files absent from the tree: {missing} {extra_in_sdist[:10]}; differing text files: {len(text)}")
        agg = collections.defaultdict(list)
        for f in text:
            old = git(a.repo, "cat-file", "blob", tree[f][1]).decode().splitlines(); new = read(f).decode().splitlines()
            for l in difflib.unified_diff(old, new, lineterm="", n=0):
                if l[:1] in "+-" and l[:3] not in ("+++", "---"): agg[l].append(f)
        for l, fs in sorted(agg.items(), key=lambda kv: -len(kv[1])):
            print(f"{len(fs):3d}x  {l[:150]}   [{', '.join(fs[:3])}{', and more' if len(fs)>3 else ''}]")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repo", required=True); ap.add_argument("--sdist", required=True)
    ap.add_argument("--since"); ap.add_argument("--until"); ap.add_argument("--range")
    ap.add_argument("--remap", action="append", default=[], metavar="SDIST=REPO")
    ap.add_argument("--remap-prefix", action="append", default=[], metavar="SDIST_DIR/=REPO_DIR/")
    ap.add_argument("--skip", action="append", default=[], metavar="SDIST_PATH")
    ap.add_argument("--explain"); ap.add_argument("--top", type=int, default=8); ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args(argv)
    mapping = build_mapping(a.remap, a.remap_prefix)
    skip = SKIP | set(a.skip)
    sd = sdist_blobs(a.sdist, mapping, skip)
    tops = sorted({p.split("/")[0] for p in sd})
    if a.explain:
        return explain(a, sd, tops, mapping, skip)
    cmd = ["log", "--format=%H %cI"]
    if a.range: cmd.append(a.range)
    if a.since: cmd.append("--since=" + a.since)
    if a.until: cmd.append("--until=" + a.until)
    commits = [l.split() for l in git(a.repo, *cmd).decode().splitlines()]
    dates = dict(commits)
    res = []
    with Pool(a.jobs) as p:
        for c, tb in p.imap_unordered(tree_blobs, [(a.repo, c, tops) for c, _ in commits], chunksize=8):
            diff = sorted(f for f, o in sd.items() if tb.get(f) != o)
            res.append((len(diff), dates[c], c, diff))
    res.sort()
    print(f"# {a.sdist}: {len(sd)} sdist files compared, {len(commits)} commits scanned")
    for n, d, c, diff in res[:a.top]:
        print(f"{n}\t{c}\t{d}\t{' '.join(diff[:12])}{' and more' if len(diff)>12 else ''}")


if __name__ == "__main__":
    sys.exit(main())
