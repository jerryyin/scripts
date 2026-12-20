#!/usr/bin/env python3
"""record_tool_runs.py: a tree's tool calls as its unit tests make them, to compare a base and a head tree's.

  record_tool_runs.py record --tool NAME [--tool NAME]... TESTS_DIR OUT.jsonl [TEST_FILE...]
  record_tool_runs.py compare [--added-only REGEX]... [--mask REGEX]... BASE.jsonl HEAD.jsonl

record runs the unittest files TEST_FILE (default every test_*.py) of TESTS_DIR (a directory of a detached clone) in
this process with subprocess.run wrapped, and writes one JSON line per call whose first three words name a --tool
(its basename): the test's id, the call's index in that test, the tool, whether it is a dry run (--dry-run among its
words or DRY_RUN=1 in its environment), its exit status, and its argv, stdout and stderr with the run's own values
masked: <HERE> TESTS_DIR, <REPO> its checkout, <TMP> a path under the temporary directory, <NOW> a time read from
the clock (a date from yesterday to two days on), <PID> a pid= or pgid= value, the number after a word `pid` or
`pgid`, and a word equal to the id of a process the tests started or of the recording process or its group (4 digits
or more: PID_RULE; prio-watch.sh's calls take their group as a positional word), <GIT> a 40-hex string a test's setUp
set as an attribute (a stand-in repository's commit) and <git> its 7- to 12-character prefix. It prints the counts
of tests, failures, errors, skips, calls and dry runs; exit 1 when a test failed.
compare prints, per tool and dry run or run, the calls identical in argv, status, stdout and stderr, those that
differ, and those of a test id and index only one side has, each non-identical call by name. With --added-only REGEX
(repeatable), a call whose argv and status are equal and whose head stdout and stderr are the base's with lines
inserted, each matching a REGEX (re.search) and none removed or changed, counts as added= (listed as "added TEST
#INDEX"): a head that adds a variant or an option prints its line where the base's output is otherwise unchanged.
With --mask REGEX (repeatable; e.g. "(?s)usage: .*?(?=\\n\\S+: error:)" for an argparse usage block, which every
refusal prints and a new option rewraps, or 'line [0-9]+, in' for a traceback's line numbers), a call whose argv and
status are equal and whose stdout and stderr are equal once every match of each REGEX is replaced by <MASK> on both
sides counts as masked= (listed as "masked TEST #INDEX"); --added-only then reads the masked outputs (MASK_RULE).
"""
import difflib, json, os, re, subprocess, sys, tempfile, unittest


def only_added(base, head, patterns):
    """head is base with lines inserted, each matching a pattern, none removed or changed."""
    if base is None or head is None:
        return base == head
    x, y = base.splitlines(), head.splitlines()
    for tag, _, _, j1, j2 in difflib.SequenceMatcher(None, x, y, autojunk=False).get_opcodes():
        if tag != "equal" and (tag != "insert" or not all(any(p.search(l) for p in patterns) for l in y[j1:j2])):
            return False
    return True


MASK_RULE = ("compare --mask REGEX: stdout and stderr of both sides with every match of each REGEX (in the order "
             "given) replaced by <MASK>; a call not identical but equal so in argv, status, stdout and stderr counts "
             "as masked=, and --added-only compares the masked outputs")


def masked(text, masks):
    """text with every match of each mask pattern replaced by <MASK> (MASK_RULE); None stays None."""
    if text is None:
        return None
    for p in masks:
        text = p.sub("<MASK>", text)
    return text


def compare(a_path, b_path, added_only=(), masks=()):
    load = lambda p: {(r["test"], r["index"]): r for r in map(json.loads, open(p))}
    a, b = load(a_path), load(b_path)
    keys = sorted(set(a) | set(b))
    by = {}
    for k in keys:
        ra, rb = a.get(k), b.get(k)
        tool = (ra or rb)["tool"]
        dry = (ra or rb)["dry"]
        s = by.setdefault((tool, dry), {"same": 0, "masked": [], "added": [], "differ": [], "only_base": [],
                                        "only_head": []})
        if ra is None:
            s["only_head"].append(k)
        elif rb is None:
            s["only_base"].append(k)
        elif all(ra[f] == rb[f] for f in ("argv", "rc", "stdout", "stderr")):
            s["same"] += 1
        elif masks and ra["argv"] == rb["argv"] and ra["rc"] == rb["rc"] and all(
                masked(ra[f], masks) == masked(rb[f], masks) for f in ("stdout", "stderr")):
            s["masked"].append(k)
        elif added_only and ra["argv"] == rb["argv"] and ra["rc"] == rb["rc"] and all(
                only_added(masked(ra[f], masks), masked(rb[f], masks), added_only) for f in ("stdout", "stderr")):
            s["added"].append(k)
        else:
            s["differ"].append(k)
    for (tool, dry), s in sorted(by.items()):
        added = (f"\tmasked={len(s['masked'])}" if masks else "") + (f"\tadded={len(s['added'])}" if added_only else "")
        print(f"{tool}\t{'dry-run' if dry else 'run'}\tidentical={s['same']}{added}\tdiffer={len(s['differ'])}"
              f"\tonly_base={len(s['only_base'])}\tonly_head={len(s['only_head'])}")
        for k in s["differ"] + s["only_base"] + s["only_head"]:
            print(f"  {k[0]} #{k[1]}")
        for k in s["masked"]:
            print(f"  masked {k[0]} #{k[1]}")
        for k in s["added"]:
            print(f"  added {k[0]} #{k[1]}")


def main():
    import argparse
    ap = argparse.ArgumentParser(prog="record_tool_runs.py")
    sub = ap.add_subparsers(dest="mode", required=True)
    r = sub.add_parser("record")
    r.add_argument("--tool", action="append", required=True)
    r.add_argument("tests_dir")
    r.add_argument("out")
    r.add_argument("test_file", nargs="*")
    c = sub.add_parser("compare")
    c.add_argument("--added-only", action="append", default=[], type=re.compile, metavar="REGEX")
    c.add_argument("--mask", action="append", default=[], type=re.compile, metavar="REGEX",
                   help="replace every match by <MASK> in both sides' stdout and stderr before comparing (MASK_RULE)")
    c.add_argument("base")
    c.add_argument("head")
    a = ap.parse_args()
    if a.mode == "compare":
        return compare(a.base, a.head, a.added_only, a.mask)
    tools = set(a.tool)
    here, out = os.path.realpath(a.tests_dir), os.path.abspath(a.out)
    repo = subprocess.run(["git", "-C", here, "rev-parse", "--show-toplevel"], capture_output=True, text=True,
                          check=True).stdout.strip()
    tmps = sorted({tempfile.gettempdir(), os.path.realpath(tempfile.gettempdir())}, key=len, reverse=True)
    import datetime
    now = datetime.datetime.now(datetime.timezone.utc)
    days = [(now + datetime.timedelta(days=d)).strftime("%Y-%m-%d") for d in (-1, 0, 1, 2)]
    os.chdir(here)
    sys.path.insert(0, here)
    state = {"test": None, "index": 0, "hashes": set()}
    recs = []
    hexre = re.compile(r"^[0-9a-f]{40}$")

    orig_setup = unittest.TestCase._callSetUp

    def call_setup(self):
        state.update(test=self.id(), index=0, hashes=set())
        orig_setup(self)
        for v in vars(self).values():
            if isinstance(v, str) and hexre.match(v):
                state["hashes"].add(v)
    unittest.TestCase._callSetUp = call_setup

    # PID_RULE: the ids of processes the tests start (every Popen, so subprocess.run's too) and the recorder's own
    orig_popen_init = subprocess.Popen.__init__

    def popen_init(self, *args, **kw):
        orig_popen_init(self, *args, **kw)
        state["pids"].add(str(self.pid))
    subprocess.Popen.__init__ = popen_init
    state["pids"] = {str(os.getpid()), str(os.getpgid(0))}
    pid_re = {}

    def pid_pattern():
        key = frozenset(p for p in state["pids"] if len(p) >= 4)
        if pid_re.get("key") != key:
            pid_re.update(key=key, re=re.compile(r"(?<![\w.])(?:" + "|".join(sorted(key, key=len, reverse=True))
                                                 + r")(?!\w)") if key else None)
        return pid_re["re"]

    def mask(s):
        if s is None:
            return None
        if isinstance(s, bytes):
            s = s.decode("utf-8", "replace")
        for h in state["hashes"]:
            s = s.replace(h, "<GIT>")
            for n in (12, 10, 8, 7):
                s = re.sub(r"\b" + h[:n] + r"\b", "<git>", s)
        s = s.replace(here, "<HERE>").replace(repo, "<REPO>")
        for t in tmps:
            s = re.sub(re.escape(t) + r"/[A-Za-z0-9_.-]+", "<TMP>", s)
        for d in days:  # a time the run read from the clock (the tests' own times are fixed, days before)
            s = re.sub(d + r"[T ][0-9:]{8}(\.[0-9]+)?Z?", "<NOW>", s)
        s = re.sub(r"\b(pgid|pid)([= ])[0-9]+\b", r"\1\2<PID>", s)
        pids = pid_pattern()
        return pids.sub("<PID>", s) if pids else s

    orig_run = subprocess.run

    def run(*args, **kw):
        cmd = args[0] if args else kw.get("args")
        done = orig_run(*args, **kw)
        words = [str(x) for x in cmd] if isinstance(cmd, (list, tuple)) else [str(cmd)]
        tool = next((os.path.basename(w) for w in words[:3] if os.path.basename(w) in tools), None)
        if tool and state["test"]:
            env = kw.get("env") or {}
            dry = "--dry-run" in words or env.get("DRY_RUN") == "1"
            recs.append({"test": state["test"], "index": state["index"], "tool": tool, "dry": dry,
                         "argv": [mask(w) for w in words], "rc": done.returncode,
                         "stdout": mask(done.stdout) if isinstance(done.stdout, (str, bytes)) else None,
                         "stderr": mask(done.stderr) if isinstance(done.stderr, (str, bytes)) else None})
            state["index"] += 1
        return done
    subprocess.run = run

    files = a.test_file or sorted(f for f in os.listdir(here) if f.startswith("test_") and f.endswith(".py"))
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(f[:-3]) for f in files)
    result = unittest.TextTestRunner(stream=sys.stderr, verbosity=1).run(suite)
    with open(out, "w") as fh:
        for r in recs:
            fh.write(json.dumps(r, sort_keys=True) + "\n")
    print(f"tests={result.testsRun} failures={len(result.failures)} errors={len(result.errors)} "
          f"skipped={len(result.skipped)} calls={len(recs)} dry={sum(r['dry'] for r in recs)}")
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
