"""Fixture-read audit: with FIXTURE_AUDIT_LOG set, append the absolute path of every file a Python process opens
whose path contains "fixtures" (an audit hook; put this directory first on PYTHONPATH, as ../fixture_audit.sh does)."""
import os
import sys

_LOG = os.environ.get("FIXTURE_AUDIT_LOG")
_busy = [False]


def _hook(event, args):
    if event != "open" or not _LOG or _busy[0]:
        return
    path = args[0]
    if not isinstance(path, (str, bytes, os.PathLike)):
        return
    path = os.fsdecode(path)
    if "fixtures" not in path:
        return
    _busy[0] = True  # the log's own open is not recorded
    try:
        with open(_LOG, "a") as log:
            log.write(os.path.abspath(path) + "\n")
    finally:
        _busy[0] = False


sys.addaudithook(_hook)
