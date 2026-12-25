"""capture-equivalence.sh's toolkit modes: a capture compared with itself is all `same`, and a change shows as
`differ` (or, on a changed fixture, `subset`) in exactly the records it touches; --base-head captures two commits
of a stand-in repository and compares them. No GPU, no server.

The trees are trimmed copies of this checkout: one reference layout (SGLang TP2, no serving configuration, so no
job is emitted) for --toolkit, and tokenspeed/serving with numerics/range_compare.py and profiling/gpu_activity.py for --decompose (no
run directories).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TOOL = HERE / "capture-equivalence.sh"
LAYOUT = "sglang-dspark5-tp2"


def run(*argv: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["bash", str(TOOL), *argv], env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", **(env or {})},
                          text=True, capture_output=True)


def compare(a: Path, b: Path, *names: str) -> tuple[int, dict[str, str], str]:
    """(exit status, {record: verdict} of the printed records, counts line)."""
    done = run("--compare", str(a), str(b), *names)
    lines = done.stdout.splitlines()
    verdicts = {line.split(" ", 1)[1]: line.split(" ", 1)[0] for line in lines
                if line and not line.startswith(("    ", "counts ", "masked texts:"))}
    return done.returncode, verdicts, lines[-1]


JOB = """# config: /c/x.json sha256 {config}
# recipe: /r/x.sh sha256 {recipe} common /r/c.sh
set -euo pipefail
if ! sha256sum --quiet -c - >&2 <<'TOOL_SUMS'
{manage}  {manage_path}
{table}  /t/kv-capacity.json
TOOL_SUMS
then exit 2; fi
exec python3 /s/manage_server.py run --config /c/x.json
"""


class JobCompareTest(unittest.TestCase):
    """An emitted job that differs only in digests (its header's and its TOOL_SUMS lines') is same-run; a TOOL_SUMS
    path or any command line still differs."""

    def job(self, out: Path, **fields: str) -> None:
        values = {"config": "1" * 64, "recipe": "2" * 64, "manage": "3" * 64, "manage_path": "/s/manage_server.py",
                  "table": "4" * 64, **fields}
        (out / "emit").mkdir(parents=True, exist_ok=True)
        (out / "emit" / "m__x.job").write_text(JOB.format(**values))

    def test_tool_sums_digests_are_same_run_and_paths_differ(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            self.job(tmp / "a")
            self.job(tmp / "b", config="5" * 64, manage="6" * 64, table="7" * 64)
            rc, verdicts, _ = compare(tmp / "a", tmp / "b", "emit/m__x")
            self.assertEqual((rc, verdicts), (0, {"emit/m__x.job": "same-run"}))
            self.job(tmp / "c", manage_path="/elsewhere/manage_server.py")
            rc, verdicts, _ = compare(tmp / "a", tmp / "c", "emit/m__x")
            self.assertEqual((rc, verdicts), (1, {"emit/m__x.job": "differ"}))


PORT_JOB = """# config: /c/x.json sha256 {config}
# recipe: {root}/m/tokenspeed-x-dp2.sh sha256 {recipe} variant plain
set -euo pipefail
if ! sha256sum --quiet -c - >&2 <<'TOOL_SUMS'
{manage}  /s/manage_server.py
{recipe}  {root}/m/tokenspeed-x-dp2.sh
{siblings}TOOL_SUMS
then exit 2; fi
exec python3 /s/manage_server.py run \\
  --command-file {root}/m/tokenspeed-x-dp2.sh \\
{measured}  --record 'recipe_argv=bash {root}/m/tokenspeed-x-dp2.sh --print-argv' \\
  --server-env {env}
"""


class PortCompareTest(unittest.TestCase):
    """same-port: an emitted job whose recipe is a port of the other's (another recipe root) and whose only other
    difference is the measured sibling *-common.sh scripts of other engines; a --print-argv record or an .out record
    that differs only in the recipe and common paths and digests. Any other difference still differs."""

    def job(self, out: Path, root: str, engines: tuple[str, ...], env: str = "RECIPE_X=1") -> None:
        siblings = "".join(f"{'8' * 64}  {root}/m/{e}-x-common.sh\n" for e in engines)
        measured = "".join(f"  --measure-tool {root}/m/{e}-x-common.sh \\\n" for e in engines)
        (out / "emit").mkdir(parents=True, exist_ok=True)
        (out / "emit" / "m__x.job").write_text(PORT_JOB.format(
            config="1" * 64, recipe="2" * 64, manage="3" * 64, root=root, siblings=siblings, measured=measured, env=env))

    def test_a_ported_recipe_root_is_same_port(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            self.job(tmp / "a", "/at/recipes", ("atom", "sglang", "tokenspeed", "vllm"))
            self.job(tmp / "b", "/tk/serving/recipes", ("sglang", "tokenspeed", "vllm"))
            done = run("--compare", str(tmp / "a"), str(tmp / "b"), "emit/m__x")
            self.assertEqual(done.returncode, 0, done.stdout)
            lines = done.stdout.splitlines()
            self.assertEqual(lines[0], "same-port emit/m__x.job")
            self.assertEqual(lines[1].strip(), "other engines' sibling lines left out: a 6, b 4")
            self.assertIn("-<sha256>  <recipe-root>/m/atom-x-common.sh", [x.strip() for x in lines])
            self.assertIn("---measure-tool <recipe-root>/m/atom-x-common.sh \\", [x.strip() for x in lines])
            # the TokenSpeed sibling itself is compared: one side without it differs
            self.job(tmp / "c", "/tk/serving/recipes", ("sglang", "vllm"))
            self.assertEqual(compare(tmp / "a", tmp / "c", "emit/m__x")[:2], (1, {"emit/m__x.job": "differ"}))
            # so does a server variable
            self.job(tmp / "d", "/tk/serving/recipes", ("sglang", "tokenspeed", "vllm"), env="RECIPE_X=2")
            self.assertEqual(compare(tmp / "a", tmp / "d", "emit/m__x")[:2], (1, {"emit/m__x.job": "differ"}))

    def test_a_record_that_differs_only_in_its_files_places_is_same_port(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            rec = {"schema_version": 1, "layout": "dp2tp2", "variant": {"kv_cache_dtype": "fp8"},
                   "variant_id": "kv=fp8,chunk=8192", "recipe": "/at/m/r.sh", "recipe_sha256": "1" * 64,
                   "common": "/at/m/c.sh", "common_sha256": "2" * 64, "env": {}, "argv": ["serve", "--x"]}
            port = {**rec, "recipe": "/tk/m/r.sh", "common": "/tk/m/c.sh", "common_sha256": "3" * 64}
            other = {**port, "argv": ["serve", "--y"]}
            for side, doc in (("a", rec), ("b", port), ("c", other)):
                (tmp / side / "argv").mkdir(parents=True)
                (tmp / side / "argv" / "r.txt").write_text(json.dumps(doc) + "\n")
                (tmp / side / "argv" / "r.rc").write_text("0\n")
                (tmp / side / "emit").mkdir()
                (tmp / side / "emit" / "m__x.out").write_text(json.dumps({"recipe_argv": doc}, indent=1) + "\nrc=0\n")
            self.assertEqual(compare(tmp / "a", tmp / "b", "r", "out/m__x")[:2],
                             (0, {"argv/r.txt": "same-port", "out/m__x.out": "same-port"}))
            self.assertEqual(compare(tmp / "a", tmp / "c", "r", "out/m__x")[:2],
                             (1, {"argv/r.txt": "differ:argv,common,common_sha256,recipe",
                                  "out/m__x.out": "differ:argv,common,common_sha256,recipe"}))
            # only a digest differs (the recipe edited in place): same-run, for an argv and an .out record alike
            (tmp / "d" / "argv").mkdir(parents=True)
            (tmp / "d" / "argv" / "r.txt").write_text(json.dumps({**rec, "recipe_sha256": "4" * 64}) + "\n")
            (tmp / "d" / "argv" / "r.rc").write_text("0\n")
            (tmp / "d" / "emit").mkdir()
            (tmp / "d" / "emit" / "m__x.out").write_text(
                json.dumps({"recipe_argv": {**rec, "recipe_sha256": "4" * 64}}, indent=1) + "\nrc=0\n")
            self.assertEqual(compare(tmp / "a", tmp / "d", "r", "out/m__x")[:2],
                             (0, {"argv/r.txt": "same-run", "out/m__x.out": "same-run"}))
            (tmp / "b" / "argv" / "r.rc").write_text("2\n")
            self.assertEqual(compare(tmp / "a", tmp / "b", "r")[1], {"argv/r.txt": "differ:rc"})

    def test_an_emission_that_failed_is_named_not_differ_text(self) -> None:
        """r2-tk-fix2: with TS_SRC not a git checkout both captures' emissions ended in a CalledProcessError and rc=1,
        and --compare printed differ:text for byte-identical outputs; it is differ:rc, each failed side named"""
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            fail = ("Traceback (most recent call last):\nsubprocess.CalledProcessError: Command '['git', '-C', "
                    "'/dummy/tokenspeed', 'rev-parse', 'HEAD']' returned non-zero exit status 128.\nrc=1\n")
            ok = json.dumps({"recipe_argv": {"argv": ["serve"], "env": {}}}) + "\nrc=0\n"
            for side, text in (("a", fail), ("b", fail), ("c", ok)):
                (tmp / side / "emit").mkdir(parents=True)
                (tmp / side / "emit" / "m__x.out").write_text(text)
            for other, failed in (("b", ("a", "b")), ("c", ("a",))):
                done = run("--compare", str(tmp / "a"), str(tmp / other), "out/m__x")
                self.assertEqual(done.returncode, 1, done.stdout)
                lines = done.stdout.splitlines()
                self.assertEqual(lines[0], "differ:rc out/m__x.out")
                self.assertEqual([x.strip()[:28] for x in lines[1:1 + len(failed)]],
                                 [f"emission failed in {x}: rc=1: " for x in failed])
                self.assertIn("CalledProcessError", lines[1])
            self.assertEqual(compare(tmp / "c", tmp / "c", "out/m__x")[:2], (0, {"out/m__x.out": "same"}))


@unittest.skipUnless(os.environ.get("AMD_TRACKING_ROOT"), "set AMD_TRACKING_ROOT (the port's original recipes)")
class TokenSpeedPortCaptureTest(unittest.TestCase):
    def test_the_port_s_ds_records_are_amd_trackings(self) -> None:
        """--toolkit's ds-<layout>-* records (ds_records, the amd-tracking-tree mode's list and host dummies) of
        amd-tracking's TokenSpeed recipes and of this checkout's port (trimmed trees: the recipes only, no
        configuration): every record of a ported layout is same-port with its exit status, and the port alone has its
        ds-<layout>-obs-* records. The port accepts two more RECIPE_SESSION_AFFINITY values (its obs-affinity records),
        so its refusal of another value (affinity-bad) names them: the one reason that differs, and only by that list.
        The port refuses RECIPE_PETIT_SHARED_EXPERT_AUX_STREAM=on on the Gluon Petit layouts, where amd-tracking exports
        the variable the TokenSpeed the port serves does not read: those ds-<petit layout>-*-auxon* records alone
        differ (text: the port prints nothing, its reason names TOKENSPEED_DSV41_SHARED_EXPERT_SERIAL)."""
        original = Path(os.environ["AMD_TRACKING_ROOT"]) / "apps" / "inference_engine_benchmark" / "recipes"
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            at = tmp / "at" / "serving" / "recipes"
            tk = tmp / "tk" / "serving" / "recipes"
            for root, source in ((at, original), (tk, HERE / "recipes")):
                (root / "deepseek-v4.1-flash").mkdir(parents=True)
                shutil.copy2(source / "tokenspeed-recipe-common.sh", root)
                for f in (source / "deepseek-v4.1-flash").glob("tokenspeed-dspark5-*.sh"):
                    shutil.copy2(f, root / "deepseek-v4.1-flash")
            env = {"AMD_TRACKING_ROOT": "/dummy/amd-tracking", "TS_SRC": "/dummy/tokenspeed", "TS_COMMIT": "0" * 40}
            done = run("--toolkit", str(tmp / "at"), str(tmp / "a"), env=env)
            self.assertEqual(done.returncode, 0, done.stderr)
            done = run("--toolkit", str(tmp / "tk"), str(tmp / "b"), env=env)
            self.assertEqual(done.returncode, 0, done.stderr)
            ported = sorted(p.stem for p in (tmp / "b" / "argv").glob("ds-*.txt") if "-obs-" not in p.name)
            layouts = {"dp2tp2", "tp2ep1", "dp4ep4-petit", "dp8ep8-petit"}
            self.assertEqual({n.split("-kv")[0].removeprefix("ds-") for n in ported if "-kv" in n}, layouts)
            self.assertEqual(ported, sorted(p.stem for p in (tmp / "a" / "argv").glob("ds-*.txt")
                                            if any(p.name.startswith(f"ds-{l}-") for l in layouts)))
            rc, verdicts, counts = compare(tmp / "a", tmp / "b", *ported)
            self.assertEqual(len(verdicts), len(ported))
            departs = {r for r in verdicts if "-petit-" in r and "-auxon" in r}
            accepted = set()  # by amd-tracking: dp4ep4 14 (chunk 2560, 4096), dp8ep8 8 (2560; 4096 is above its bound)
            for record in departs:
                stem = record.removeprefix("argv/").removesuffix(".txt")
                a_txt, b_txt, a_err, b_err = ((tmp / side / "argv" / f"{stem}.{ext}").read_text()
                                              for side, ext in (("a", "txt"), ("b", "txt"), ("a", "err"), ("b", "err")))
                self.assertEqual(b_txt, "", record)
                if a_txt:
                    accepted.add(record)
                    self.assertEqual(verdicts[record], "differ:text", record)
                    self.assertIn("the switch is TOKENSPEED_DSV41_SHARED_EXPERT_SERIAL", b_err, record)
                else:  # refused on both sides (e.g. a chunk above Petit's bound), each with its first reason
                    self.assertEqual(verdicts[record], "same", record)
                    self.assertTrue(b_err == a_err or "the switch is TOKENSPEED_DSV41_SHARED_EXPERT_SERIAL" in b_err,
                                    record)
            self.assertEqual(len(accepted), 22, sorted(accepted))
            verdicts = {r: v for r, v in verdicts.items() if r not in departs}
            # an accepted record is same-port; a refused one prints nothing and is same, with the same reason
            self.assertEqual(set(verdicts.values()), {"same", "same-port"}, counts)
            for record, verdict in verdicts.items():
                stem = record.removeprefix("argv/").removesuffix(".txt")
                text, err = ((tmp / side / "argv" / f"{stem}.{ext}").read_text() for side in ("a",) for ext in ("txt", "err"))
                self.assertEqual(verdict == "same", text == "", record)
                if verdict == "same":
                    if stem.endswith("-affinity-bad"):
                        self.assertIn("expected off or correlation-id\n", err, record)
                        err = err.replace("expected off or correlation-id\n", "expected off, correlation-id, "
                                          "correlation-id-min-load or correlation-id-p2c-tokens\n")
                    self.assertEqual(err, (tmp / "b" / "argv" / f"{stem}.err").read_text(), record)
            obs = sorted(p.stem for p in (tmp / "b" / "argv").glob("ds-*-obs-*.txt"))
            # 21 observability records, 7 of the prefill cap, 3 + 5 + 4 of the Engram storage variants (the table, its
            # layout and the Iris shards), 2 session-affinity values, 3 of the serial shared expert and 6 of live
            # rebalancing (RECIPE_EPLB, with the trivial seed of redundant experts and its refusal without it, the
            # 4 of RECIPE_EPLB_ROUTE_HASH and the 4 of RECIPE_EPLB_MIN_BALANCE_GAIN) and 5 + 3 of the rebuilt DeepSeek
            # V4.1 configuration (RECIPE_DSV41_REBUILT, RECIPE_DSV41_WO_A_FP8) a layout
            self.assertEqual(len(obs), 4 * (21 + 7 + 12 + 2 + 3 + 16 + 8))
            self.assertEqual(sum("-obs-dsv41-rebuilt-" in n for n in obs), 4 * 5)
            self.assertEqual(sum("-obs-dsv41-woa-" in n for n in obs), 4 * 3)
            self.assertEqual(sum("-obs-eplb-" in n for n in obs), 4 * 16)
            self.assertEqual(sum("-obs-eplb-route-hash-" in n for n in obs), 4 * 4)
            self.assertEqual(sum("-obs-eplb-min-gain-" in n for n in obs), 4 * 4)
            self.assertEqual(sum("-obs-serial-" in n for n in obs), 4 * 3)
            self.assertEqual(sum("-obs-cap-" in n for n in obs), 4 * 7)
            self.assertEqual(sum("-obs-engram-" in n for n in obs), 4 * 12)
            self.assertEqual(sum("-obs-engram-iris-" in n for n in obs), 4 * 4)
            self.assertEqual(sum("-obs-engram-layout-" in n for n in obs), 4 * 5)
            self.assertEqual(sum("-obs-affinity-" in n for n in obs), 4 * 2)
            self.assertEqual(set(compare(tmp / "a", tmp / "b", *obs)[1].values()), {"only-b"})


class ToolkitCaptureTest(unittest.TestCase):
    def test_same_tree_same_and_one_flag_differs(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            recipes = tmp / "tree" / "serving" / "recipes"
            (recipes / "deepseek-v4.1-flash").mkdir(parents=True)
            shutil.copy2(HERE / "recipes" / "reference-recipe-common.sh", recipes)
            for f in ("sglang-dspark5-common.sh", f"{LAYOUT}.sh"):
                shutil.copy2(HERE / "recipes" / "deepseek-v4.1-flash" / f, recipes / "deepseek-v4.1-flash")
            # no configuration, so nothing reads these
            env = {"AMD_TRACKING_ROOT": "/dummy/amd-tracking", "TS_SRC": "/dummy/tokenspeed"}
            for out in ("a", "b"):
                done = run("--toolkit", str(tmp / "tree"), str(tmp / out), env=env)
                self.assertEqual(done.returncode, 0, done.stderr)
            records = sorted((tmp / "a" / "argv").glob("*.txt"))
            # concurrencies x acceptance x logging, RECIPE_STATE_DIR at each concurrency and a relative one, default, nomodel
            self.assertEqual(len(records), 13 * 3 * 4 + 13 + 1 + 2)
            rc, verdicts, counts = compare(tmp / "a", tmp / "b")
            self.assertEqual((rc, verdicts, counts), (0, {}, f"counts same={len(records)}"))
            # one flag of one override block (C=16) changed: exactly that block's accepted records differ (the
            # refused acceptance and logging values print no argv)
            layout = recipes / "deepseek-v4.1-flash" / f"{LAYOUT}.sh"
            text = layout.read_text()
            self.assertEqual(text.count("--swa-prefix-tails 1024"), 1)
            layout.write_text(text.replace("--swa-prefix-tails 1024", "--swa-prefix-tails 2048"))
            done = run("--toolkit", str(tmp / "tree"), str(tmp / "c"), env=env)
            self.assertEqual(done.returncode, 0, done.stderr)
            rc, verdicts, counts = compare(tmp / "a", tmp / "c")
            c16 = {f"argv/ref-{LAYOUT}-c16-al{al}-log{log}.txt" for al in ("off", "3.51") for log in ("off", "1", "40")}
            c16.add(f"argv/ref-{LAYOUT}-c16-state.txt")
            self.assertEqual(rc, 1)
            # every other record differs only in the recipe's digest (same-run)
            self.assertEqual({r for r, v in verdicts.items() if v != "same-run"}, c16)
            self.assertEqual({verdicts[r] for r in c16}, {"differ:text"})  # the argv lines differ
            self.assertEqual(counts, f"counts differ={len(c16)} same={len(records) - len(verdicts)} "
                                     f"same-run={len(verdicts) - len(c16)}")
            # a record named alone; an exit status that differs
            self.assertEqual(compare(tmp / "a", tmp / "c", f"ref-{LAYOUT}-c32-aloff-logoff")[1],
                             {f"argv/ref-{LAYOUT}-c32-aloff-logoff.txt": "same-run"})
            (tmp / "c" / "argv" / f"ref-{LAYOUT}-c32-aloff-logoff.rc").write_text("1\n")
            self.assertEqual(compare(tmp / "a", tmp / "c", f"ref-{LAYOUT}-c32-aloff-logoff")[1],
                             {f"argv/ref-{LAYOUT}-c32-aloff-logoff.txt": "differ:rc"})


class BaseHeadTest(unittest.TestCase):
    """--base-head: two commits of a repository, each captured by its own capture-equivalence.sh on a detached clone
    at one path in turn (testing/base_head.sh), then compared with --all-records."""

    def test_two_commits_captured_at_one_path_and_compared(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            src = tmp / "src"
            recipes = src / "serving" / "recipes"
            (recipes / "deepseek-v4.1-flash").mkdir(parents=True)
            shutil.copy2(TOOL, src / "serving")
            shutil.copy2(HERE / "recipes" / "reference-recipe-common.sh", recipes)
            for f in ("sglang-dspark5-common.sh", f"{LAYOUT}.sh"):
                shutil.copy2(HERE / "recipes" / "deepseek-v4.1-flash" / f, recipes / "deepseek-v4.1-flash")
            git_env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
                       "GIT_COMMITTER_EMAIL": "t@t"}
            commits = []
            for step in ("base", "head"):
                if step == "head":  # one flag of one override block (C=16), as ToolkitCaptureTest changes it
                    layout = recipes / "deepseek-v4.1-flash" / f"{LAYOUT}.sh"
                    layout.write_text(layout.read_text().replace("--swa-prefix-tails 1024", "--swa-prefix-tails 2048"))
                for cmd in (["init", "-q"], ["add", "-A"], ["commit", "-q", "-m", step]):
                    if cmd[0] != "init" or step == "base":
                        subprocess.run(["git", "-C", str(src), *cmd], check=True, env=git_env, capture_output=True)
                commits.append(subprocess.run(["git", "-C", str(src), "rev-parse", "HEAD"], check=True, text=True,
                                              capture_output=True).stdout.strip())
            c1, c2 = commits
            env = {"AMD_TRACKING_ROOT": "/dummy/amd-tracking", "TS_SRC": "/dummy/tokenspeed"}
            records = 13 * 3 * 4 + 13 + 1 + 2
            done = run("--base-head", "--toolkit", str(src), c1, c1, str(tmp / "same"), env=env)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertEqual(done.stdout, f"base {c1} exit 0\nhead {c1} exit 0\ncounts same={records}\n")
            done = run("--base-head", "--toolkit", str(src), c1, c2, str(tmp / "diff"), env=env)
            self.assertEqual(done.returncode, 1, done.stderr)
            lines = done.stdout.splitlines()
            self.assertEqual(lines[:2], [f"base {c1} exit 0", f"head {c2} exit 0"])
            verdicts = {line.split(" ", 1)[1]: line.split(" ", 1)[0] for line in lines[2:-1]}
            c16 = {f"argv/ref-{LAYOUT}-c16-al{al}-log{log}.txt" for al in ("off", "3.51") for log in ("off", "1", "40")}
            c16.add(f"argv/ref-{LAYOUT}-c16-state.txt")
            self.assertEqual({r for r, v in verdicts.items() if v != "same-run"}, c16)
            self.assertEqual({verdicts[r] for r in c16}, {"differ:text"})
            self.assertEqual(lines[-1], f"counts differ={len(c16)} same={records - len(verdicts)} "
                                        f"same-run={len(verdicts) - len(c16)}")
            # each side captured at the one path, the clone left at the head
            self.assertEqual(sorted(p.name for p in (tmp / "diff").iterdir()),
                             ["base", "base.err", "base.out", "base.rc", "head", "head.err", "head.out", "head.rc",
                              "tree", "tree.jobs"])
            self.assertTrue((tmp / "diff" / "head" / "capture" / "argv" / f"ref-{LAYOUT}-default.txt").is_file())
            # a capture that fails is named and nothing is compared; a mode it does not run is a usage error
            done = run("--base-head", "--toolkit", str(src), c1, c2, str(tmp / "fail"), env={"TS_SRC": ""})
            self.assertEqual(done.returncode, 1)
            self.assertIn("--base-head: the base capture exited 1", done.stderr)
            self.assertNotIn("counts", done.stdout)
            self.assertEqual(run("--base-head", "--emit", str(src), c1, c2, str(tmp / "x")).returncode, 2)


@unittest.skipUnless(os.environ.get("AMD_TRACKING_ROOT"), "set AMD_TRACKING_ROOT (manage_server.py needs it)")
class EmitCaptureTest(unittest.TestCase):
    def test_two_manage_servers_compare_line_by_line(self) -> None:
        """--emit of one configuration by two copies of the port: same; a copy whose job template differs in one
        line: every job differs in exactly that line, printed under its verdict."""
        config = HERE / "config" / "deepseek-v4.1-flash" / "agentic-sglang-dp2tp2-c64.json"
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            ts = tmp / "ts"
            ts.mkdir()
            git = ["git", "-C", str(ts), "-c", "user.name=t", "-c", "user.email=t@t"]
            subprocess.run([*git, "init", "-q"], check=True)
            subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", "x"], check=True)
            head = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
            copies = {}
            for side in ("a", "b", "c"):
                (tmp / side).mkdir()
                for f in ("manage_server.py", "gpu_admission.py"):
                    shutil.copy2(HERE / f, tmp / side / f)
                copies[side] = tmp / side / "manage_server.py"
            text = copies["c"].read_text()
            copies["c"].write_text(text.replace('log "run on GPUs $GPUS"', 'log "run on the GPUs $GPUS"', 1))
            env = {"TS_SRC": str(ts), "TS_COMMIT": head, "EMIT_RECIPE_ROOT": str(HERE / "recipes")}
            for side in copies:
                done = run("--emit", str(copies[side]), str(tmp / f"out-{side}"), str(config), env=env)
                self.assertEqual(done.returncode, 0, done.stderr)
            jobs = sorted(p.name for p in (tmp / "out-a" / "emit").glob("*.job"))
            names = json.loads(config.read_text())["clients"]
            self.assertEqual(len(jobs), 1 + len(names))
            rc, verdicts, counts = compare(tmp / "out-a", tmp / "out-b")
            # the jobs differ only in the path of the manage_server.py they exec (and the toolkit checkout measured)
            self.assertEqual(rc, 1)
            done = run("--compare", str(tmp / "out-a"), str(tmp / "out-c"))
            detail = [line.strip() for line in done.stdout.splitlines() if line.startswith("    ")]
            self.assertIn('-log "run on GPUs $GPUS"', detail)
            self.assertIn('+log "run on the GPUs $GPUS"', detail)

    def test_emit_server_port_config_emits_at_each_configurations_own_port(self) -> None:
        """--emit passes --server-port EMIT_SERVER_PORT (default 32600); EMIT_SERVER_PORT=config passes none, so the
        job serves at the configuration's own server.port."""
        config = HERE / "config" / "deepseek-v4.1-flash" / "agentic-sglang-dp2tp2-c64.json"
        own = json.loads(config.read_text())["server"]["port"]
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            ts = tmp / "ts"
            ts.mkdir()
            git = ["git", "-C", str(ts), "-c", "user.name=t", "-c", "user.email=t@t"]
            subprocess.run([*git, "init", "-q"], check=True)
            subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", "x"], check=True)
            head = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
            env = {"TS_SRC": str(ts), "TS_COMMIT": head, "EMIT_RECIPE_ROOT": str(HERE / "recipes")}
            for port, want in ((None, 32600), ("31000", 31000), ("config", own)):
                with self.subTest(EMIT_SERVER_PORT=port):
                    out = tmp / f"out-{port}"
                    done = run("--emit", str(HERE / "manage_server.py"), str(out), str(config),
                               env={**env, **({"EMIT_SERVER_PORT": port} if port else {})})
                    self.assertEqual(done.returncode, 0, done.stderr)
                    text = (out / "emit" / f"deepseek-v4.1-flash__{config.stem}.out").read_text()
                    self.assertTrue(text.endswith("rc=0\n"), text[-2000:])
                    record = json.loads(text.rsplit("rc=", 1)[0])
                    self.assertEqual(record["server_port"], want)
                    self.assertIn(f"--health-url http://127.0.0.1:{want}/readiness",
                                  (out / "emit" / f"deepseek-v4.1-flash__{config.stem}.job").read_text())


class DecomposeCaptureTest(unittest.TestCase):
    def test_same_tree_same_and_changed_fixture_reported(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            serving = tmp / "tree" / "tokenspeed" / "serving"
            shutil.copytree(ROOT / "tokenspeed" / "serving", serving, ignore=shutil.ignore_patterns("__pycache__"))
            for sub, f in (("numerics", "range_compare.py"), ("profiling", "gpu_activity.py")):  # what they import
                (tmp / "tree" / sub).mkdir()
                shutil.copy2(ROOT / sub / f, tmp / "tree" / sub)
            for out in ("a", "b"):
                done = run("--decompose", str(tmp / "tree"), str(tmp / out))
                self.assertEqual(done.returncode, 0, done.stderr)
            outputs = sorted((tmp / "a" / "decompose").iterdir())
            rc, verdicts, counts = compare(tmp / "a", tmp / "b")
            self.assertEqual((rc, verdicts, counts), (0, {}, f"counts same={len(outputs)}"))
            # the vLLM fixture's first stats line dropped: only outputs on that fixture change, and the meta file
            # tells the fixtures changed
            log = serving / "fixtures" / "engine-logs" / "vllm-dp2-stats-lines.log"
            lines = log.read_text().splitlines(keepends=True)
            self.assertIn("Avg prompt tput", lines[0])
            log.write_text("".join(lines[1:]))
            done = run("--decompose", str(tmp / "tree"), str(tmp / "c"))
            self.assertEqual(done.returncode, 0, done.stderr)
            rc, verdicts, counts = compare(tmp / "a", tmp / "c")
            # e2e_decompose.py's vLLM breakdown and batch_log.py pressure --engine vllm count one stats line fewer
            # (the gap table's rounded window means do not move)
            changed = {f"decompose/e2e-fx-vll{k}.{s}" for k in ("", "-router") for s in ("json", "out")}
            changed |= {f"decompose/fx-vll-vllm-pressure{k}.out" for k in ("", "-json")}
            self.assertEqual((rc, verdicts), (1, dict.fromkeys(changed, "differ")))
            self.assertEqual(counts, f"counts differ={len(changed)} same={len(outputs) - len(changed)}")

    def test_a_tokenspeed_run_gap_tables_and_windowed_line_gaps_are_captured(self) -> None:
        """TS_RUN (here a kept point: server.stderr.log and aiperf/profile_export.jsonl) is decomposed like the
        reference runs, and every input gets line-gaps --window --summary and the gap tables."""
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            serving = tmp / "tree" / "tokenspeed" / "serving"
            shutil.copytree(ROOT / "tokenspeed" / "serving", serving, ignore=shutil.ignore_patterns("__pycache__"))
            for sub, f in (("numerics", "range_compare.py"), ("profiling", "gpu_activity.py")):
                (tmp / "tree" / sub).mkdir()
                shutil.copy2(ROOT / sub / f, tmp / "tree" / sub)
            point = tmp / "point"
            subprocess.run([sys.executable, "-c", "import sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); "
                            "from log_fixtures import write_agentic_c1; write_agentic_c1(Path(sys.argv[2]))",
                            str(serving), str(tmp / "synthetic")], check=True)
            (point / "aiperf").mkdir(parents=True)
            shutil.copy2(tmp / "synthetic" / "server.log", point / "server.stderr.log")
            shutil.copy2(tmp / "synthetic" / "profile_export.jsonl", point / "aiperf" / "profile_export.jsonl")
            done = run("--decompose", str(tmp / "tree"), str(tmp / "a"), env={"TS_RUN": str(point)})
            self.assertEqual(done.returncode, 0, done.stderr)
            out = tmp / "a" / "decompose"
            for record in ("e2e-run-ts", "gap-run-ts", "gap-table", "gap-table-nopressure", "run-ts-tokenspeed-pressure-json",
                           "run-ts-tokenspeed-line-gaps-window", "ts-agentic-tokenspeed-line-gaps-window",
                           "fx-sgl-sglang-line-gaps-window"):
                self.assertEqual((out / f"{record}.rc").read_text(), "rc=0\n", (out / f"{record}.err").read_text())
            header = (out / "gap-table.out").read_text().splitlines()[0]
            self.assertTrue(header.startswith("| part") and "| ts-agentic |" in header and "| run-ts |" in header, header)
            self.assertIn("run-ts / ts-agentic", header)
            # the synthetic run is the ts-agentic input itself: every ratio of its column to that one is 1 (or "-")
            cells = lambda row: [cell.strip() for cell in row.strip("|").split("|")]
            column = cells(header).index("run-ts / ts-agentic")
            parts = (out / "gap-table.out").read_text().split("\n\n")[0].splitlines()[2:]  # the first table's rows
            ratios = {cells(row)[column] for row in parts if row.startswith("| ")}
            self.assertLessEqual(ratios, {"1.000", "-"}, ratios)


class BoardCaptureTest(unittest.TestCase):
    def test_same_tree_same_a_message_differs_and_the_waiting_sampler_only_adds(self) -> None:
        """--board of a trimmed tree (board/leased-job.sh and board/gpu-job.sh) twice: byte-equal, the four cases
        with their exit statuses; a changed stderr message differs in each case's stderr only; with
        GPU_LEASE_WAIT_STATUS_EVERY_S=1 each case gains lease-status-waiting.txt and calls.log only `status` lines."""
        with tempfile.TemporaryDirectory() as name:
            tmp = Path(name)
            (tmp / "tree" / "board").mkdir(parents=True)
            for f in ("leased-job.sh", "gpu-job.sh"):
                shutil.copy2(ROOT / "board" / f, tmp / "tree" / "board")
            env = {"GPU_LEASE_WAIT_STATUS_EVERY_S": "", "GPU_JOB_LEASE_STATUS_EVERY_S": ""}  # the defaults, off
            for out in ("a", "b"):
                done = run("--board", str(tmp / "tree"), str(tmp / out), env=env)
                self.assertEqual(done.returncode, 0, done.stderr)
            board = tmp / "a" / "board"
            files = sorted(p for p in board.rglob("*") if p.is_file())
            rc, verdicts, counts = compare(tmp / "a", tmp / "b")
            self.assertEqual((rc, verdicts, counts), (0, {}, f"counts same={len(files)}"))
            cases = {"one": "7", "refused": "75", "lockfail": "2", "sets": "3"}
            self.assertEqual({p.name for p in board.iterdir()}, set(cases))
            for case, status in cases.items():
                self.assertEqual(((board / case / "rc").read_text(), (board / case / "rec" / "rc").read_text()),
                                 (status + "\n",) * 2, case)
                self.assertEqual((board / case / "rec" / "pgid").read_text(), "<PGID>\n")
            self.assertEqual((board / "one" / "stdout").read_text(), "hip=0,1,2,3,4,5,6,7 c=0\n")
            self.assertEqual((board / "sets" / "stdout").read_text(), "hip=2,3\n")
            calls = (board / "one" / "calls.log").read_text().splitlines()
            self.assertTrue(calls[0].startswith("run --gpus 0,1,2,3,4,5,6,7 --name capture-one-rec --wait 31536000 "
                                                "--job-dir <WORK>/one/rec/lease-20270115T080000000000000 -- "
                                                "<WORK>/bin/gpu-lock env HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 "
                                                "<TREE>/board/gpu-job.sh <WORK>/one/rec bash -c "), calls)
            self.assertEqual(calls[1:], ["lock " + calls[0].split(" <WORK>/bin/gpu-lock ", 1)[1], "status", "status"])
            self.assertIn("stopped 0,1", (board / "sets" / "calls.log").read_text().splitlines())
            self.assertEqual((board / "one" / "rec" / "times.txt").read_text().splitlines(),
                             [f"{k} 2027-01-15T08:00:00.000Z" for k in ("lock_acquired_utc", "start_utc", "end_utc")]
                             + ["exit_status 7"])
            self.assertEqual(run("--board", str(tmp / "tree"), str(tmp / "a"), env=env).returncode, 2)  # exists
            # one stderr message of leased-job.sh changed: each case's stderr differs, nothing else
            script = tmp / "tree" / "board" / "leased-job.sh"
            text = script.read_text()
            self.assertEqual(text.count('"leased-job: lock wait '), 1)
            script.write_text(text.replace('"leased-job: lock wait ', '"leased-job: lease wait '))
            done = run("--board", str(tmp / "tree"), str(tmp / "c"), env=env)
            self.assertEqual(done.returncode, 0, done.stderr)
            rc, verdicts, counts = compare(tmp / "a", tmp / "c")
            self.assertEqual((rc, verdicts), (1, {f"board/{c}/stderr": "differ" for c in cases}))
            self.assertEqual(counts, f"counts differ=4 same={len(files) - 4}")
            # the waiting sampler on, where the tree has it: the four lease-status-waiting.txt records are new and
            # a calls.log differs only by the sampler's `status` calls (their number depends on timing)
            script.write_text(text)
            if "GPU_LEASE_WAIT_STATUS_EVERY_S" not in text:
                self.skipTest("this tree's leased-job.sh has no GPU_LEASE_WAIT_STATUS_EVERY_S")
            done = run("--board", str(tmp / "tree"), str(tmp / "d"), env={**env, "GPU_LEASE_WAIT_STATUS_EVERY_S": "1"})
            self.assertEqual(done.returncode, 0, done.stderr)
            rc, verdicts, _ = compare(tmp / "a", tmp / "d")
            self.assertEqual(rc, 1)
            self.assertEqual({r for r, v in verdicts.items() if v == "only-b"},
                             {f"board/{c}/rec/lease-status-waiting.txt" for c in cases})
            self.assertLessEqual({r for r, v in verdicts.items() if v != "only-b"},
                                 {f"board/{c}/calls.log" for c in cases})
            for case in cases:
                before = (tmp / "a" / "board" / case / "calls.log").read_text().splitlines()
                after = (tmp / "d" / "board" / case / "calls.log").read_text().splitlines()
                self.assertEqual([line for line in after if line != "status"],
                                 [line for line in before if line != "status"], case)
                self.assertGreaterEqual(after.count("status"), before.count("status"), case)
                waiting = (tmp / "d" / "board" / case / "rec" / "lease-status-waiting.txt").read_text()
                self.assertIn(" ended: ", waiting.splitlines()[-1], case)


if __name__ == "__main__":
    unittest.main()
