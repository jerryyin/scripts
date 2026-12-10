#!/usr/bin/env python3
"""CPU tests for server_args_diff.py on two small synthetic server_args.py files (no TokenSpeed import)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import server_args_diff  # noqa: E402

OLD = '''import argparse
import dataclasses


@dataclasses.dataclass
class ServerArgs:
    chunked_prefill_size: int | None = 8192
    trust_remote_code: bool = True
    gone_field: int = 1
    plain: str = "a"

    @staticmethod
    def add_cli_args(parser):
        parser.add_argument("--chunked-prefill-size", type=int, default=ServerArgs.chunked_prefill_size)
        parser.add_argument("--trust-remote-code", action=argparse.BooleanOptionalAction, default=False)
        parser.add_argument("--gone-flag", action="store_true")
        group = parser.add_argument_group("x")
        group.add_argument("-p", "--plain", default="a")
        parser.add_argument("positional")
'''
NEW = '''import argparse
import dataclasses


@dataclasses.dataclass
class ServerArgs:
    chunked_prefill_size: int | None = None
    trust_remote_code: bool = False
    plain: str = "a"
    short_prefill_aging: str = "bypass"

    @staticmethod
    def add_cli_args(parser):
        parser.add_argument("--chunked-prefill-size", type=int, default=ServerArgs.chunked_prefill_size)
        parser.add_argument("--trust-remote-code", action=argparse.BooleanOptionalAction,
                            default=ServerArgs.trust_remote_code)
        group = parser.add_argument_group("x")
        group.add_argument("-p", "--plain", default="a")
        parser.add_argument("--short-prefill-aging", default=ServerArgs.short_prefill_aging)
'''
EXPECTED = """flags old=4 new=4; fields old=4 new=4
NEW flag --short-prefill-aging line 19 default=ServerArgs.short_prefill_aging action=None
GONE flag --gone-flag
CHANGED flag --trust-remote-code line 15: ('False', 'argparse.BooleanOptionalAction', None) -> ('ServerArgs.trust_remote_code', 'argparse.BooleanOptionalAction', None)
NEW field short_prefill_aging line 10 = 'bypass'
GONE field gone_field
CHANGED field chunked_prefill_size line 7: 8192 -> None
CHANGED field trust_remote_code line 8: True -> False"""


def write(d: str) -> tuple[Path, Path]:
    old, new = Path(d) / "old_server_args.py", Path(d) / "new_server_args.py"
    old.write_text(OLD)
    new.write_text(NEW)
    return old, new


def test_lines_list_new_gone_and_changed_flags_and_fields() -> None:
    """A flag is its first --name (a short alias kept beside it; a positional is no flag); its default, action and
    type are compared as source text, so ServerArgs.x in place of a literal is a change; the unchanged --plain and
    --chunked-prefill-size flags are not listed (only the field default behind the latter changed)."""
    with tempfile.TemporaryDirectory() as d:
        old, new = write(d)
        out = subprocess.run([sys.executable, str(HERE / "server_args_diff.py"), str(old), str(new)],
                             capture_output=True, text=True, check=True).stdout
    assert out.rstrip("\n") == EXPECTED


def test_json_and_repo_specs_give_the_same_differences() -> None:
    """--json holds the same differences; --repo DIR reads REV:PATH specs with git show, as from files."""
    with tempfile.TemporaryDirectory() as d:
        old, new = write(d)
        res = server_args_diff.diff(server_args_diff.read(OLD), server_args_diff.read(NEW))
        assert server_args_diff.render(res) == EXPECTED
        got = json.loads(subprocess.run([sys.executable, str(HERE / "server_args_diff.py"), str(old), str(new), "--json"],
                                        capture_output=True, text=True, check=True).stdout)
        assert got == json.loads(json.dumps(res))
        assert got["flags"]["gone"] == ["--gone-flag"] and got["fields"]["new"][0]["default"] == "'bypass'"
        repo = Path(d) / "repo"
        env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
               "GIT_COMMITTER_EMAIL": "t@t", "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
        revs = []
        subprocess.run(["git", "init", "-q", str(repo)], check=True, env=env)
        for text in (OLD, NEW):
            (repo / "server_args.py").write_text(text)
            subprocess.run(["git", "-C", str(repo), "add", "server_args.py"], check=True, env=env)
            subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "x"], check=True, env=env)
            revs.append(subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], check=True, env=env,
                                       capture_output=True, text=True).stdout.strip())
        out = subprocess.run([sys.executable, str(HERE / "server_args_diff.py"), "--repo", str(repo),
                              f"{revs[0]}:server_args.py", f"{revs[1]}:server_args.py"],
                             capture_output=True, text=True, check=True, env=env).stdout
        assert out.rstrip("\n") == EXPECTED
        bad = subprocess.run([sys.executable, str(HERE / "server_args_diff.py"), "--repo", str(repo),
                              f"{revs[0]}:missing.py", f"{revs[1]}:server_args.py"], capture_output=True, text=True,
                             env=env)
        assert bad.returncode == 1 and "missing.py" in bad.stderr


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
