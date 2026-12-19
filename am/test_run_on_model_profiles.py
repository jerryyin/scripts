from __future__ import annotations

import subprocess
from pathlib import Path

import pytest


RUNNER = Path(__file__).resolve().parent / "run_on_model.sh"
# run_on_model.sh's package directories in its detection order: it exits 1 ("neither /am-ffm nor /ffm found")
# before reading any option when neither exists, so the tests that run it need the AM simulator's package
# (the AM profiles: /am-ffm, the first it takes) or any package (the FFM refusal).
AM_PACKAGE = Path("/am-ffm")
PACKAGES = (AM_PACKAGE, Path("/ffm"))
needs_am = pytest.mark.skipif(not AM_PACKAGE.is_dir(), reason="no AM simulator package (/am-ffm)")
needs_package = pytest.mark.skipif(not any(p.is_dir() for p in PACKAGES),
                                   reason="no simulator package (neither /am-ffm nor /ffm)")


def _profile_environment(profile: str) -> dict[str, str]:
    result = subprocess.run(
        [str(RUNNER), "--backend", "am", "--am-profile", profile, "--", "/usr/bin/env"],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)


@needs_am
@pytest.mark.parametrize(
    ("profile", "xcc", "cp", "trace", "per_dispatch"),
    [
        ("trace", "1", "1", "1", "0"),
        ("profile", "1", "1", "0", "1"),
        ("8xcc-profile", "8", "8", "0", "1"),
    ],
)
def test_am_profiles_are_explicit_and_validated(profile, xcc, cp, trace, per_dispatch):
    env = _profile_environment(profile)
    assert env["RUN_ON_MODEL_AM_PROFILE"] == profile
    assert env["RUN_ON_MODEL_AM_TOPOLOGY_XCC"] == xcc
    assert env["RUN_ON_MODEL_AM_TOPOLOGY_CP"] == cp
    assert env["RUN_ON_MODEL_AM_TOPOLOGY_SE_PER_XCC"] == "2"
    assert env["RUN_ON_MODEL_AM_TOPOLOGY_CU_PER_XCC"] == "16"
    assert env["RUN_ON_MODEL_AM_CLOCK_PERIOD_PS"] == "555"
    assert env["RUN_ON_MODEL_AM_TRACE_ENABLED"] == trace
    assert env["RUN_ON_MODEL_AM_PER_DISPATCH_COUNTERS"] == per_dispatch
    assert env["RUN_ON_MODEL_AM_PACKAGE_VERSION"] == "rocdtif-7.13-am+ffmlite-mi400-r6.06"
    assert env["RUN_ON_MODEL_AM_MODEL_VERSION"] == "mi400.8869230.487"

    if trace == "0":
        assert "sq_ttrace" not in env["DtifExtraModelArgs"]
        assert "-no_itrace" in env["DtifExtraTestArgs"]
    if per_dispatch == "1":
        assert "monitors.counters.perf.dump_on_draw=true" in env["DtifGeneralArgs"]


@needs_package
def test_am_profile_is_rejected_for_ffm():
    result = subprocess.run(
        [str(RUNNER), "--backend", "ffm", "--am-profile", "profile", "--", "/usr/bin/true"],
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert result.returncode != 0
    assert "--am-profile is valid only with the AM backend" in result.stderr


def test_the_skips_follow_the_runners_package_detection():
    """The skip conditions above name the directories run_on_model.sh detects, in its order; without either the
    runner exits 1 with its reason (the case the skips stand for)."""
    text = RUNNER.read_text()
    order = [text.index(f"if [[ -d {PACKAGES[0]} ]]"), text.index(f"elif [[ -d {PACKAGES[1]} ]]")]
    assert order == sorted(order)
    if any(p.is_dir() for p in PACKAGES):
        return
    result = subprocess.run([str(RUNNER), "--", "/usr/bin/true"], check=False, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert result.returncode == 1 and "neither /am-ffm nor /ffm found" in result.stderr
