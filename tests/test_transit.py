"""Unit tests for generic GTFS + live GPS TransitTracker using synthetic fixtures."""

from __future__ import annotations

import datetime
import io
import os
import pathlib
import sys
import tempfile
import unittest
import zipfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from transit import TransitTracker, estimate_delay_s, parse_gtfs_zip


def _build_synthetic_gtfs(path: pathlib.Path, today: datetime.date) -> None:
    ds_today = today.strftime("%Y%m%d")
    ds_yest = (today - datetime.timedelta(days=1)).strftime("%Y%m%d")
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(
            "stops.txt",
            "stop_id,stop_name,stop_lat,stop_lon\n"
            "S_PREV1,Prev Stop 1,50.0000,20.0000\n"
            "S_PREV2,Prev Stop 2,50.0000,20.0080\n"
            "S_TARGET,Main Stop,50.0000,20.0160\n"
            "S_OTHER,Other Stop,50.0500,20.0500\n",
        )
        zf.writestr(
            "routes.txt",
            "route_id,route_short_name\n"
            "R1,100\n"
            "R2,502\n",
        )
        zf.writestr(
            "calendar_dates.txt",
            f"service_id,date,exception_type\n"
            f"SVC_DAY,{ds_today},1\n"
            f"SVC_YEST,{ds_yest},1\n",
        )
        zf.writestr(
            "trips.txt",
            "trip_id,route_id,service_id,trip_headsign\n"
            "T_DAY,R1,SVC_DAY,Central Station\n"
            "T_EXP,R2,SVC_DAY,Harbor\n"
            "T_NIGHT,R2,SVC_YEST,Night Depot\n",
        )
        zf.writestr(
            "stop_times.txt",
            "trip_id,arrival_time,departure_time,stop_id,stop_sequence\n"
            "T_DAY,12:00:00,12:00:00,S_PREV1,1\n"
            "T_DAY,12:04:00,12:04:00,S_PREV2,2\n"
            "T_DAY,12:08:00,12:08:00,S_TARGET,3\n"
            "T_EXP,12:06:00,12:06:00,S_PREV1,1\n"
            "T_EXP,12:12:00,12:12:00,S_TARGET,2\n"
            "T_NIGHT,24:05:00,24:05:00,S_TARGET,1\n"
            "T_DAY,12:20:00,12:20:00,S_OTHER,4\n",
        )


class TestTransitTracker(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.gtfs_zip = pathlib.Path(self.tmp.name) / "gtfs.zip"
        self.cache_json = pathlib.Path(self.tmp.name) / "transit-cache.json"
        self.today = datetime.date(2026, 6, 15)
        _build_synthetic_gtfs(self.gtfs_zip, self.today)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_parse_gtfs_and_live_delay_and_passed(self) -> None:
        cache = parse_gtfs_zip(self.gtfs_zip, {"S_TARGET"}, today=self.today)
        self.assertEqual(len(cache["departures"]), 3)
        self.assertIn("S_PREV1", cache["stops"])
        self.assertNotIn("S_OTHER", cache["stops"])

        t_day = next(d for d in cache["departures"] if d["trip_id"] == "T_DAY")
        # Vehicle halfway between S_PREV2 (12:04) and S_TARGET (12:08) at 12:09 -> +3 min (180 s) late
        veh_mid = {"lat": 50.0000, "lon": 20.0120}
        delay_s, passed = estimate_delay_s(t_day, veh_mid, cache["stops"], 12 * 3600 + 9 * 60)
        self.assertFalse(passed)
        self.assertIsNotNone(delay_s)
        self.assertAlmostEqual(delay_s or 0, 180, delta=10)

        # Vehicle already 400 m past S_TARGET at 12:10 -> passed = True
        veh_past = {"lat": 50.0000, "lon": 20.0220}
        _, passed2 = estimate_delay_s(t_day, veh_past, cache["stops"], 12 * 3600 + 10 * 60)
        self.assertTrue(passed2)

    def test_get_departures_midnight_wrap_and_live_override(self) -> None:
        cache = parse_gtfs_zip(self.gtfs_zip, {"S_TARGET"}, today=self.today)
        tr = TransitTracker()
        tr.gtfs_url = "https://example.invalid/gtfs.zip"
        tr.stop_ids = {"S_TARGET"}
        tr.label = "Main Stop"
        tr._cache = cache
        tr._status = "ok"

        # 00:02 on today should include yesterday's 24:05 trip (in 3 min)
        early = datetime.datetime.combine(self.today, datetime.time(0, 2)).astimezone()
        res_early = tr.get_departures(now_dt=early, vehicles={})
        self.assertEqual(len(res_early["departures"]), 1)
        self.assertEqual(res_early["departures"][0]["line"], "502")
        self.assertEqual(res_early["departures"][0]["in_min"], 3)

        # 12:03 with T_DAY delayed by +3 min (ETA 12:11, T_EXP scheduled 12:12)
        midday = datetime.datetime.combine(self.today, datetime.time(12, 3)).astimezone()
        v_ts = datetime.datetime.combine(self.today, datetime.time(12, 3)).astimezone().isoformat()
        # At 12:03 vehicle is at S_PREV1 (scheduled 12:00) -> +180 s delay -> ETA 12:11 (8 min)
        vehicles = {"T_DAY": {"trip_id": "T_DAY", "lat": 50.0000, "lon": 20.0000, "timestamp": v_ts}}
        res = tr.get_departures(now_dt=midday, vehicles=vehicles)
        self.assertEqual(res["live_count"], 1)
        self.assertEqual(res["departures"][0]["line"], "100")
        self.assertTrue(res["departures"][0]["live"])
        self.assertEqual(res["departures"][0]["delay_min"], 3)
        self.assertEqual(res["departures"][0]["in_min"], 8)

    def test_spoken_summary(self) -> None:
        cache = parse_gtfs_zip(self.gtfs_zip, {"S_TARGET"}, today=self.today)
        tr = TransitTracker()
        tr.gtfs_url = "https://example.invalid/gtfs.zip"
        tr.stop_ids = {"S_TARGET"}
        tr.label = "Main Stop"
        tr._cache = cache
        tr._status = "ok"
        now_dt = datetime.datetime.combine(self.today, datetime.time(12, 3)).astimezone()
        orig_get = tr.get_departures
        tr.get_departures = lambda: orig_get(now_dt=now_dt, vehicles={})
        txt = tr.spoken_summary(limit=2)
        self.assertIn("Main Stop", txt)
        self.assertIn("line 100", txt)
        self.assertIn("Central Station", txt)


if __name__ == "__main__":
    unittest.main()
