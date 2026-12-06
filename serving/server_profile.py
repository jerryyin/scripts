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
    return r.status, data[:2000].decode(errors="replace")


def _call(base_url: str, path: str, payload: dict | None, timeout: float) -> dict:
    t0 = time.time()
    try:
        status, body = control(base_url, path, payload, timeout)
    except (OSError, http.client.HTTPException) as exc:
        status, body = None, f"{type(exc).__name__}: {exc}"
    t1 = time.time()
    return {"call": path, "payload": payload if payload is not None else {}, "requested_at": _utc(t0),
            "answered_at": _utc(t1), "seconds": round(t1 - t0, 3), "status": status, "response": body}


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
    record.update(activities=acts, output_dir=out, ok=record["status"] == 200)
    return record


def stop(base_url: str, output_dir: str, timeout: float = CONTROL_TIMEOUT_SECONDS) -> dict:
    """POST /stop_profile and list what the profile wrote to output_dir."""
    out = os.path.abspath(output_dir)
    record = _call(base_url, "/stop_profile", None, timeout)
    record.update(output_dir=out, files=sorted(os.listdir(out)) if os.path.isdir(out) else [],
                  ok=record["status"] == 200)
    return record
