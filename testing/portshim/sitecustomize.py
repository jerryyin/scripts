"""Confine a test run's TCP/UDP binds to a port block (PORT_SHIM_RANGE=LO-HI): a bind to port 0 (kernel-chosen)
takes the first free port of the block from a random start; a bind to a fixed port outside the block is allowed but
appended to PORT_SHIM_LOG (pid, address) so a run shows whether any happened. Loaded through PYTHONPATH by
run_owner_tests.sh's OWNER_TESTS_PORT_RANGE (it shadows a system sitecustomize for the tests' processes). Promoted
from dsv41-mi355-dep8-feature-ablation r2-tk-fix3's portshim/sitecustomize.py (SHA-256
499c049db9fea51f472b9858e9bcbe3f8b2586a094a6e090f372cbca8541abd5), its code unchanged: the owner tests bind port 0,
which the kernel takes from the ephemeral range, outside a campaign's port block, and the container may not unshare
a network namespace.

PORT_SHIM_HOST_NETNS (run_owner_tests.sh sets it to its own /proc/self/ns/net): a process in another network
namespace (a test that runs its job under `unshare -rn`, as serving/test_reference_recipes.py's AtomDep8StartTest
does) binds nothing of the host's, so the shim leaves its binds alone and logs none of them
(dsv41-mi355-c256-1024-vs-vllm-atom r1-tk-promote read such binds of 26051, 40871 and 40872 as host ones)."""
import os
import random
import socket


def _own_netns() -> str:
    try:
        return os.readlink("/proc/self/ns/net")
    except OSError:
        return ""


_RANGE = os.environ.get("PORT_SHIM_RANGE", "")
_LOG = os.environ.get("PORT_SHIM_LOG", "")
_HOST_NETNS = os.environ.get("PORT_SHIM_HOST_NETNS", "")
if _RANGE and not (_HOST_NETNS and _own_netns() not in ("", _HOST_NETNS)):
    _lo, _hi = (int(x) for x in _RANGE.split("-"))
    _orig_bind = socket.socket.bind

    def _bind(self, address):
        if self.family in (socket.AF_INET, socket.AF_INET6) and isinstance(address, tuple) and len(address) >= 2:
            if address[1] == 0:
                ports = list(range(_lo, _hi + 1))
                start = random.randrange(len(ports))
                last = None
                for port in ports[start:] + ports[:start]:
                    try:
                        return _orig_bind(self, (address[0], port) + tuple(address[2:]))
                    except OSError as exc:  # in use: the next one
                        last = exc
                raise last
            if not (_lo <= address[1] <= _hi) and _LOG:
                try:
                    with open(_LOG, "a", encoding="utf-8") as f:
                        f.write(f"{os.getpid()} {address!r}\n")
                except OSError:
                    pass
        return _orig_bind(self, address)

    socket.socket.bind = _bind
