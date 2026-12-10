#!/usr/bin/env python3
"""List TokenSpeed server options and defaults that differ between two server_args.py files.

Reads both files with ast (nothing is imported, so no GPU runtime starts and no TokenSpeed install is needed): every
add_argument call's first --flag with its default, action and type (as source text), and every ServerArgs dataclass
field's default. Prints one count line, then NEW / GONE / CHANGED lines, flags first, each sorted by name, with the
newer file's line numbers:

    flags old=N new=M; fields old=N new=M
    NEW flag --x line L default=D action=A
    GONE flag --y
    CHANGED flag --z line L: (default, action, type) -> (default, action, type)
    NEW field f line L = D
    GONE field g
    CHANGED field h line L: D_old -> D_new

Defaults set or changed inside the resolve and validate functions are not defaults here: read those functions' diff.

usage: server_args_diff.py OLD NEW [--repo DIR] [--json]
  OLD, NEW   server_args.py files, or with --repo REV:PATH specs read by `git -C DIR show REV:PATH`
             (e.g. f18e8ad2:python/tokenspeed/runtime/utils/server_args.py)
  --json     one JSON object {"counts", "flags": {"new", "gone", "changed"}, "fields": {...}} instead of the lines

Moved from dsv41-mi355-dep8-main-baseline round 1's r1-args-audit (server_args_diff.py, SHA-256
8ea84f89de7e6274c298752ca7c60ac522a11104e717c130d9d2507112c62d8e), which listed TokenSpeed main 0eb81a54's options
against f18e8ad2 with it; --repo and --json are new. Tests: test_server_args_diff.py.
"""
import argparse
import ast
import json
import subprocess
import sys


def read_source(spec, repo=None):
    """The text of a server_args.py: a file path, or with repo a REV:PATH spec read by git show."""
    if repo is not None:
        return subprocess.run(["git", "-C", repo, "show", spec], check=True, capture_output=True, text=True).stdout
    with open(spec) as fh:
        return fh.read()


def read(text):
    """(flags, fields) of a server_args.py source text: flags {--flag: (line, default, action, type)} of every
    add_argument call whose positional names include a --flag (the first one), fields {name: (line, default)} of the
    ServerArgs class's annotated assignments; values are ast.unparse source text, None when absent."""
    tree = ast.parse(text)
    flags, fields = {}, {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "ServerArgs":
            for st in node.body:
                if isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name):
                    fields[st.target.id] = (st.lineno, None if st.value is None else ast.unparse(st.value))
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "add_argument":
            names = [a.value for a in node.args
                     if isinstance(a, ast.Constant) and isinstance(a.value, str) and a.value.startswith("--")]
            if names:
                kw = {k.arg: ast.unparse(k.value) for k in node.keywords if k.arg}
                flags[names[0]] = (node.lineno, kw.get("default"), kw.get("action"), kw.get("type"))
    return flags, fields


def diff(old, new):
    """The differences of two read() results as a dict: counts, and per kind (flags, fields) new / gone / changed."""
    (of, od), (nf, nd) = old, new
    res = {"counts": {"flags_old": len(of), "flags_new": len(nf), "fields_old": len(od), "fields_new": len(nd)},
           "flags": {"new": [], "gone": [], "changed": []}, "fields": {"new": [], "gone": [], "changed": []}}
    for k in sorted(set(nf) - set(of)):
        res["flags"]["new"].append({"flag": k, "line": nf[k][0], "default": nf[k][1], "action": nf[k][2]})
    res["flags"]["gone"] = sorted(set(of) - set(nf))
    for k in sorted(set(of) & set(nf)):
        if of[k][1:] != nf[k][1:]:
            res["flags"]["changed"].append({"flag": k, "line": nf[k][0], "old": list(of[k][1:]), "new": list(nf[k][1:])})
    for k in sorted(set(nd) - set(od)):
        res["fields"]["new"].append({"field": k, "line": nd[k][0], "default": nd[k][1]})
    res["fields"]["gone"] = sorted(set(od) - set(nd))
    for k in sorted(set(od) & set(nd)):
        if od[k][1] != nd[k][1]:
            res["fields"]["changed"].append({"field": k, "line": nd[k][0], "old": od[k][1], "new": nd[k][1]})
    return res


def render(res):
    c = res["counts"]
    out = [f"flags old={c['flags_old']} new={c['flags_new']}; fields old={c['fields_old']} new={c['fields_new']}"]
    out += [f"NEW flag {x['flag']} line {x['line']} default={x['default']} action={x['action']}" for x in res["flags"]["new"]]
    out += [f"GONE flag {k}" for k in res["flags"]["gone"]]
    out += [f"CHANGED flag {x['flag']} line {x['line']}: {tuple(x['old'])} -> {tuple(x['new'])}"
            for x in res["flags"]["changed"]]
    out += [f"NEW field {x['field']} line {x['line']} = {x['default']}" for x in res["fields"]["new"]]
    out += [f"GONE field {k}" for k in res["fields"]["gone"]]
    out += [f"CHANGED field {x['field']} line {x['line']}: {x['old']} -> {x['new']}" for x in res["fields"]["changed"]]
    return "\n".join(out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("old", help="the older server_args.py (a path, or REV:PATH with --repo)")
    p.add_argument("new", help="the newer server_args.py (a path, or REV:PATH with --repo)")
    p.add_argument("--repo", metavar="DIR", help="read OLD and NEW as REV:PATH from this git repository")
    p.add_argument("--json", action="store_true", help="print one JSON object")
    a = p.parse_args(argv)
    try:
        res = diff(read(read_source(a.old, a.repo)), read(read_source(a.new, a.repo)))
    except (OSError, SyntaxError, subprocess.CalledProcessError) as exc:
        detail = getattr(exc, "stderr", None) or exc
        print(f"server_args_diff.py: {str(detail).strip()}", file=sys.stderr)
        return 1
    print(json.dumps(res, indent=1) if a.json else render(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
