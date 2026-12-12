#!/usr/bin/env python3
"""A server profile framed by two control calls, the one place their code lives.

An SGLang-style server (TokenSpeed) records a profile between POST /start_profile {"activities": [A, B],
"output_dir": DIR} and POST /stop_profile; e.g. EXPERT_LOAD on a server started with
--expert-distribution-recorder-mode stat (the toolkit recipes' RECIPE_EXPERT_LOAD_RECORD=on) writes one
*.expert-load.pt a rank into DIR when the profile stops. Callers:
- serving/manage_server.py run --server-profile A,B [--server-profile-dir DIR]: around each measured client's
  admission window (a real AgentX hour);
- tokenspeed/serving/step_proxy.py drive --profile-activities A,B --profile-dir DIR: around the proxy's ramps and
  kinds.

control(base_url, path, payload) posts one call and returns (HTTP status, body text); start() and stop() post the
two calls and return their record: the call, its UTC request and answer times, seconds, status and response
(stop also lists DIR's files afterwards). A server that cannot be reached is a record with status None and the
error as response, never an exception, so a caller exiting on another failure still records the stop.
"ok" is HTTP 200, or (PARTIAL_RULE) an attention-DP gateway's HTTP 206 "partial_success" whose failures are all the
call already done on every rank: TokenSpeed's smg gateway posts the call to each of its N DP workers, the first
worker's call reaches every rank, and the other N - 1 answer "Profiling is already in progress" (start) or
"Profiling is not in progress" (stop), so a profile that did start (and stop) read as failed and manage_server.py
never posted the stop (with 8 DP workers: "Profile start: 1 succeeded, 7 failed"); such a record has "partial": true.
Tests: serving/test_server_profile.py.
"""

from __future__ import annotations

import datetime
import http.client
import json
import os
import time
import urllib.parse

CONTROL_TIMEOUT_SECONDS = 600.0  # a stop that writes a record a rank, under load
CONTROL_BODY_BYTES = 1 << 20  # the body read for judging a call (call_ok); a gateway's 206 for 8 DP workers is ~13 KB
RECORD_BODY_BYTES = 2000  # the body kept in a call's record


def _utc(t: float) -> str:
    return datetime.datetime.fromtimestamp(t, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def control(base_url: str, path: str, payload: dict | None = None,
            timeout: float = CONTROL_TIMEOUT_SECONDS) -> tuple[int, str]:
    """POST a control call (e.g. /start_profile, /stop_profile) to base_url; returns (status, body text)."""
    u = urllib.parse.urlparse(base_url)
    c = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
    try:
        c.request("POST", path, json.dumps(payload if payload is not None else {}),
                  {"Content-Type": "application/json"})
        r = c.getresponse()
        data = r.read()
    finally:
        c.close()
    return r.status, data[:CONTROL_BODY_BYTES].decode(errors="replace")


def _call(base_url: str, path: str, payload: dict | None, timeout: float) -> dict:
    t0 = time.time()
    try:
        status, body = control(base_url, path, payload, timeout)
    except (OSError, http.client.HTTPException) as exc:
        status, body = None, f"{type(exc).__name__}: {exc}"
    t1 = time.time()
    record = {"call": path, "payload": payload if payload is not None else {}, "requested_at": _utc(t0),
              "answered_at": _utc(t1), "seconds": round(t1 - t0, 3), "status": status,
              "response": body[:RECORD_BODY_BYTES], "response_bytes": len(body)}
    record["ok"] = call_ok(record, body)
    return record


PARTIAL_RULE = ("HTTP 206 partial_success counts as ok when at least one worker succeeded and every failure is the "
                "call already done by that worker: start 'Profiling is already in progress', stop 'Profiling is not in "
                "progress' (an attention-DP gateway posts the call to each DP worker and the first one reaches every rank)")
DUPLICATE_ERRORS = {"/start_profile": "Profiling is already in progress", "/stop_profile": "Profiling is not in progress"}


def call_ok(record: dict, body: str | None = None) -> bool:
    """PARTIAL_RULE: whether a control call's record (status, response) succeeded, judged on its whole body (body,
    else the record's response, which is kept to RECORD_BODY_BYTES); marks a duplicate-only 206 partial success
    with record["partial"] = True."""
    if record.get("status") == 200:
        return True
    if record.get("status") != 206:
        return False
    try:
        body = json.loads((record.get("response") if body is None else body) or "")
    except ValueError:  # a cut or non-JSON body is not judged
        return False
    duplicate = DUPLICATE_ERRORS.get(record.get("call"))
    failed = body.get("failed") or []
    if body.get("status") != "partial_success" or not body.get("successful") or duplicate is None:
        return False
    if not all(duplicate in str(item.get("error", "")) for item in failed):
        return False
    record["partial"] = True
    return True


def activity_list(activities: str | list[str]) -> list[str]:
    """'A,B' (or a list) -> ['A', 'B'], empty items dropped."""
    items = activities.split(",") if isinstance(activities, str) else list(activities)
    return [x.strip() for x in items if x.strip()]


def start(base_url: str, activities: str | list[str], output_dir: str,
          timeout: float = CONTROL_TIMEOUT_SECONDS) -> dict:
    """Create output_dir and POST /start_profile {"activities": [...], "output_dir": <its absolute path>}."""
    out = os.path.abspath(output_dir)
    os.makedirs(out, exist_ok=True)
    acts = activity_list(activities)
    record = _call(base_url, "/start_profile", {"activities": acts, "output_dir": out}, timeout)
    record.update(activities=acts, output_dir=out)
    return record


def stop(base_url: str, output_dir: str, timeout: float = CONTROL_TIMEOUT_SECONDS) -> dict:
    """POST /stop_profile and list what the profile wrote to output_dir."""
    out = os.path.abspath(output_dir)
    record = _call(base_url, "/stop_profile", None, timeout)
    record.update(output_dir=out, files=sorted(os.listdir(out)) if os.path.isdir(out) else [])
    return record
