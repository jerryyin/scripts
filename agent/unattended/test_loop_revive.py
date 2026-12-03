"""Tests of loop_revive.py's decisions (no loop, no git)."""
import datetime as dt
import json
import tempfile
import unittest
from pathlib import Path

import loop_revive as lr

NOW = dt.datetime(2026, 12, 4, 6, 0, tzinfo=dt.timezone.utc)
LIVE = {"mode": "running", "deadline_utc": "2026-12-04T14:00:00Z", "closeout_seconds": 600}


class Decide(unittest.TestCase):
    def test_dead_live_run_is_restarted(self):
        self.assertIsNone(lr.decide(LIVE, owner_live=False, now=NOW, force=False))

    def test_live_supervisor_is_left_alone_unless_forced(self):
        self.assertEqual(lr.decide(LIVE, owner_live=True, now=NOW, force=False), "supervisor is alive")
        self.assertIsNone(lr.decide(LIVE, owner_live=True, now=NOW, force=True))

    def test_terminal_run_gives_up(self):
        reason = lr.decide({**LIVE, "mode": "disarmed", "terminal_reason": "operator_stop: x"}, False, NOW, False)
        self.assertIn("not live", reason)

    def test_too_close_to_the_deadline_gives_up(self):
        late = dt.datetime(2026, 12, 4, 13, 30, tzinfo=dt.timezone.utc)
        self.assertIn("not worth a restart", lr.decide(LIVE, False, late, False))


class Files(unittest.TestCase):
    def test_newest_state_root_with_control(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp)
            for name in ("c-20261203T035856Z", "c-20261203T143217Z", "c-20261204T000000Z"):
                (parent / name).mkdir()
            for name in ("c-20261203T035856Z", "c-20261203T143217Z"):
                (parent / name / "control.json").write_text(json.dumps(LIVE))
            self.assertEqual(lr.newest_state(parent, "c").name, "c-20261203T143217Z")
            self.assertIsNone(lr.newest_state(parent, "other"))

    def test_fill_orders_needs_the_placeholder(self):
        with tempfile.TemporaryDirectory() as tmp:
            draft = Path(tmp) / "d.md"
            draft.write_text("## Orders\n\n(write what remains)\n")
            lr.fill_orders(draft, "go on")
            self.assertEqual(draft.read_text(), "## Orders\n\ngo on\n")
            with self.assertRaises(lr.GiveUp):
                lr.fill_orders(draft, "again")


if __name__ == "__main__":
    unittest.main()
