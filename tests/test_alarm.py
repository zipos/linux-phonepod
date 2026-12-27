"""Unit tests for persistent alarm scheduling, light-blast trigger, snooze/dismiss, and voice intents."""

from __future__ import annotations

import json
import os
import pathlib
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import poco_hub


class TestAlarmSystem(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.alarm_path = pathlib.Path(self.tmp.name) / "alarms.json"
        self.orig_alarm_file = poco_hub.ALARM_FILE
        poco_hub.ALARM_FILE = self.alarm_path

    def tearDown(self) -> None:
        poco_hub.ALARM_FILE = self.orig_alarm_file
        self.tmp.cleanup()

    def _make_hub(self) -> poco_hub.PocoHub:
        hub = poco_hub.PocoHub()
        # Prevent real HA calls in unit tests
        hub.control_light = lambda action, brightness_pct=None: (True, f"{action}:{brightness_pct}")
        return hub

    def test_alarm_persists_to_disk(self) -> None:
        hub = self._make_hub()
        hub.set_local_alarm({"enabled": True, "hour": 6, "minute": 45, "full_blast_light": True, "repeat_daily": True})
        self.assertTrue(self.alarm_path.exists())
        saved = json.loads(self.alarm_path.read_text(encoding="utf-8"))
        self.assertTrue(saved["enabled"])
        self.assertEqual(saved["hour"], 6)
        self.assertEqual(saved["minute"], 45)
        self.assertTrue(saved["full_blast_light"])

        # Reload into fresh instance
        hub2 = self._make_hub()
        self.assertTrue(hub2.state["alarm"]["local"]["enabled"])
        self.assertIn("06:45", hub2.state["alarm"]["label"])
        self.assertEqual(hub2.state["alarm"]["source"], "local")

    def test_trigger_alarm_blasts_light_to_100(self) -> None:
        hub = self._make_hub()
        calls: list[tuple[str, int | None]] = []

        def fake_light(action: str, brightness_pct: int | None = None):
            calls.append((action, brightness_pct))
            return True, "ok"

        hub.control_light = fake_light
        hub.trigger_alarm("Morning", full_blast_light=True, loop_sound=False)
        # Allow daemon thread to invoke control_light
        import time
        for _ in range(20):
            if calls:
                break
            time.sleep(0.02)
        self.assertEqual(calls, [("on", 100)])
        self.assertTrue(hub.state["alarm"]["ringing"])
        self.assertEqual(hub.state["mode"], "alarm")

        # Snooze clears ringing and sets snooze_until
        hub.snooze_alarm(9)
        self.assertFalse(hub.state["alarm"]["ringing"])
        self.assertIsNotNone(hub.state["alarm"]["snooze_until"])
        self.assertIn("Snooze", hub.state["alarm"]["label"])

        # Dismiss clears snooze
        hub.dismiss_alarm()
        self.assertFalse(hub.state["alarm"]["ringing"])
        self.assertIsNone(hub.state["alarm"]["snooze_until"])

    def test_voice_alarm_intents(self) -> None:
        hub = self._make_hub()
        reply = hub._try_fast_intent("set an alarm for 7:30")
        self.assertIn("07:30", reply or "")
        self.assertIn("100 percent", reply or "")
        self.assertTrue(hub.state["alarm"]["local"]["enabled"])
        self.assertEqual(hub.state["alarm"]["local"]["hour"], 7)
        self.assertEqual(hub.state["alarm"]["local"]["minute"], 30)

        reply2 = hub._try_fast_intent("wake me up at 6 45 pm")
        self.assertIn("18:45", reply2 or "")
        self.assertEqual(hub.state["alarm"]["local"]["hour"], 18)
        self.assertEqual(hub.state["alarm"]["local"]["minute"], 45)

        reply3 = hub._try_fast_intent("cancel my alarm")
        self.assertIn("off", (reply3 or "").lower())
        self.assertFalse(hub.state["alarm"]["local"]["enabled"])

    def test_optimistic_light_hold_and_word_brightness(self) -> None:
        import time
        hub = self._make_hub()
        orig_ha_token = poco_hub.HA_TOKEN
        poco_hub.HA_TOKEN = "dummy"
        try:
            hub.ha_call_service = lambda domain, service, data: True
            # Word brightness intent (matches logged "Dirt lights do like fifty percent.")
            hub.control_light = poco_hub.PocoHub.control_light.__get__(hub, poco_hub.PocoHub)
            reply = hub._try_fast_intent("Dirt lights do like fifty percent.")
            self.assertEqual(reply, "Light set to 50 percent.")
            self.assertEqual(hub.state["light"]["brightness_pct"], 50)
            self.assertEqual(hub._light_target, {"state": "on", "brightness_pct": 50})

            # Stale HA response (100%) within 6s must be ignored
            hub.ha_get_state = lambda eid: (
                {"state": "on", "attributes": {"brightness": 255}} if eid == poco_hub.HA_LIGHT_ENTITY else None
            )
            hub.refresh_ha_state()
            self.assertEqual(hub.state["light"]["brightness_pct"], 50)
            self.assertIsNotNone(hub._light_target)

            # Matching HA response (50% = 128) clears the hold
            hub.ha_get_state = lambda eid: (
                {"state": "on", "attributes": {"brightness": 128}} if eid == poco_hub.HA_LIGHT_ENTITY else None
            )
            hub.refresh_ha_state()
            self.assertEqual(hub.state["light"]["brightness_pct"], 50)
            self.assertIsNone(hub._light_target)

            # After 6s hold expires, external HA changes (25% = 64) are accepted
            hub._light_target = {"state": "on", "brightness_pct": 80}
            hub._light_set_at = time.monotonic() - 7.0
            hub.ha_get_state = lambda eid: (
                {"state": "on", "attributes": {"brightness": 64}} if eid == poco_hub.HA_LIGHT_ENTITY else None
            )
            hub.refresh_ha_state()
            self.assertEqual(hub.state["light"]["brightness_pct"], 25)
            self.assertIsNone(hub._light_target)
        finally:
            poco_hub.HA_TOKEN = orig_ha_token
            if hub._light_refresh_timer is not None:
                hub._light_refresh_timer.cancel()


if __name__ == "__main__":
    unittest.main()
