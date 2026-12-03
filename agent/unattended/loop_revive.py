#!/usr/bin/env python3
"""Keep a local-round-loop campaign's run going across a host reboot (or any supervisor death).

    loop_revive.py --campaign NAME [--repo DIR] [--authority DIR] [--state-parent DIR]
                   [--force --reason TEXT] [--note TEXT] [--dry-run]

Looks at the campaign's newest state root (STATE_PARENT/NAME-<UTC stamp>). If its run is armed or running
but its supervisor is not alive, it stops that run (stop-now) and continues it in a new state root, as
orchestration/local/docs/NEW-CAMPAIGN.md "Changing a run's rules" describes: continue-run in REPO (the
writable checkout of triton-investigations, default /root/triton-investigations), the draft's Orders filled
with a generic "continue the open round" text plus --note, a commit of the campaign directory on REPO's
current branch, AUTHORITY (default /root/triton-investigations-NAME) moved to it, doctor, publish (the
owed scheduled round first when continue-run reports one), arm with the stopped run's deadline, rounds,
timeouts and stall limit and --carry-from, and start --detach. Anything else gives up and changes nothing:
no run, a terminal run, a live supervisor, a deadline less than the closeout plus 30 minutes away, or a
doctor blocker. --force restarts a live run the same way (an operator change of rules; give --reason).

Prints one JSON line (action, reason, ids) and appends it to STATE_PARENT/NAME.revive.log. Exit 0 when it
acted or had nothing to do, 1 when a step failed (the line names it).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

DEFAULT_PARENT = Path("/root/.local/state/triton-investigations")
LIVE_MODES = {"armed", "running"}
MARGIN_SECONDS = 1800


class GiveUp(Exception):
    pass


def utc(text: str) -> dt.datetime:
    return dt.datetime.fromisoformat(text.replace("Z", "+00:00"))


def stamp(when: dt.datetime) -> str:
    return when.strftime("%Y%m%dT%H%M%SZ")


def newest_state(parent: Path, campaign: str) -> Path | None:
    roots = sorted(p for p in parent.glob(f"{campaign}-2*") if (p / "control.json").is_file())
    return roots[-1] if roots else None


def run(argv: list[str], cwd: Path | None = None) -> str:
    done = subprocess.run(argv, cwd=cwd, capture_output=True, text=True)
    if done.returncode:
        raise GiveUp(f"{' '.join(argv[:4])}... exited {done.returncode}: {(done.stderr or done.stdout)[-600:]}")
    return done.stdout


def fill_orders(draft: Path, text: str) -> None:
    body = draft.read_text(encoding="utf-8")
    if "(write what remains)" not in body:
        raise GiveUp(f"{draft}: no '(write what remains)' placeholder")
    draft.write_text(body.replace("(write what remains)", text), encoding="utf-8")


def decide(control: dict, owner_live: bool, now: dt.datetime, force: bool) -> str | None:
    """Why nothing should be done, or None to restart."""
    if control.get("mode") not in LIVE_MODES:
        return f"run is {control.get('mode')!r} ({control.get('terminal_reason')}), not live: nothing to keep going"
    if owner_live and not force:
        return "supervisor is alive"
    left = (utc(str(control["deadline_utc"])) - now).total_seconds() - int(control.get("closeout_seconds", 0))
    if left < MARGIN_SECONDS:
        return f"only {int(left)} s before the deadline's closeout: not worth a restart"
    return None


def revive(args: argparse.Namespace) -> dict:
    name = args.campaign
    repo = args.repo
    authority = args.authority or Path(f"/root/triton-investigations-{name}")
    previous = newest_state(args.state_parent, name)
    if previous is None:
        return {"action": "none", "reason": "no state root"}

    def loop(state: Path, *rest: str, campaign_root: Path | None = None) -> dict:
        root = campaign_root or authority / "investigations" / name
        out = run([sys.executable, str(authority / "orchestration/local/local-round-loop.py"),
                   "--campaign", str(root), "--state", str(state), *rest])
        return json.loads(out) if out.strip() else {}

    status = loop(previous, "status")
    control = json.loads((previous / "control.json").read_text(encoding="utf-8"))
    now = dt.datetime.now(dt.timezone.utc)
    why_not = decide(control, bool(status.get("owner_live")), now, args.force)
    record = {"state": str(previous), "run_id": control.get("run_id")}
    if why_not:
        return {"action": "none", "reason": why_not, **record}
    reason = args.reason if args.force else "supervisor not alive (host reboot or crash), restarted by loop_revive"
    if args.dry_run:
        return {"action": "would_restart", "reason": reason, **record}

    loop(previous, "stop-now", "--run-id", str(control["run_id"]), "--arm-id", str(control["arm_id"]),
         "--reason", reason)
    state = args.state_parent / f"{name}-{stamp(dt.datetime.now(dt.timezone.utc))}"
    orders = repo / "investigations" / name / "orders"
    report = loop(state, "continue-run", "--from-state", str(previous), "--draft",
                  str(orders / f"revive-{stamp(now)}.md"), campaign_root=repo / "investigations" / name)
    draft = Path(report["draft"])
    fill_orders(draft, (
        f"The previous run ({control['run_id']}) stopped: {reason} ({stamp(now)}). Continue the open round "
        "from where it stood: the worker results above say what finished; queue again every job they list "
        "as unfinished or that was running when the run stopped. The schedule and rules are unchanged; "
        f"this run ends at the same deadline, {control['deadline_utc']}." + (f"\n\n{args.note}" if args.note else "")))
    run(["git", "add", "-A", f"investigations/{name}"], cwd=repo)
    run(["git", "commit", "-q", "-m", f"{name}: continue run {control['run_id']} ({reason})"], cwd=repo)
    head = run(["git", "rev-parse", "HEAD"], cwd=repo).strip()
    run(["git", "-C", str(authority), "checkout", "-q", "--detach", head])
    blockers = loop(state, "doctor").get("blockers")
    if blockers:
        raise GiveUp(f"doctor blockers: {blockers}")
    owed = report.get("owed_scheduled_round")
    held = []
    first = authority / "investigations" / name / "orders" / draft.name
    if owed:
        first = authority / "investigations" / name / "orders" / Path(owed["orders"]).name
        held = ["--held-orders", str(authority / "investigations" / name / "orders" / draft.name)]
    generation = loop(state, "status")["generation"]
    loop(state, "publish-round", "--round-id", report["round_id"], "--orders", str(first),
         "--expected-generation", str(generation))
    generation = loop(state, "status")["generation"]
    loop(state, "arm", "--round-id", report["round_id"], "--profile", str(control["profile"]),
         "--deadline", str(control["deadline_utc"]), "--max-rounds", str(control["max_rounds"]),
         "--progress-stall-round-limit", str(control["progress_stall_round_limit"]),
         "--manager-timeout-seconds", str(control["manager_timeout_seconds"]),
         "--closeout-seconds", str(control["closeout_seconds"]), "--carry-from", str(previous), *held,
         "--expected-generation", str(generation))
    new = loop(state, "status")
    loop(state, "start", "--run-id", str(new["run_id"]), "--detach")
    armed = json.loads((state / "control.json").read_text(encoding="utf-8"))
    return {"action": "restarted", "reason": reason, "from": record, "state": str(state),
            "run_id": armed.get("run_id"), "arm_id": armed.get("arm_id"), "commit": head,
            "round_id": report["round_id"], "owed_scheduled_round": bool(owed)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--campaign", required=True)
    parser.add_argument("--repo", type=Path, default=Path("/root/triton-investigations"))
    parser.add_argument("--authority", type=Path)
    parser.add_argument("--state-parent", type=Path, default=DEFAULT_PARENT)
    parser.add_argument("--force", action="store_true", help="restart a live run too (needs --reason)")
    parser.add_argument("--reason", default="")
    parser.add_argument("--note", default="", help="text added to the continued orders")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.force and not args.reason:
        parser.error("--force needs --reason")
    try:
        line = revive(args)
        code = 0
    except GiveUp as failure:
        line, code = {"action": "failed", "reason": str(failure)}, 1
    line["at"] = stamp(dt.datetime.now(dt.timezone.utc))
    text = json.dumps(line, sort_keys=True)
    print(text)
    with (args.state_parent / f"{args.campaign}.revive.log").open("a", encoding="utf-8") as log:
        log.write(text + "\n")
    return code


if __name__ == "__main__":
    sys.exit(main())
