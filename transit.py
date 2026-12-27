"""Generic GTFS static + live GPS vehicle positions departure tracker for poco-hub.

All feed URLs, stop IDs, and labels are configured via environment variables so
the module stays completely agency- and city-agnostic.
"""

from __future__ import annotations

import collections
import csv
import datetime
import io
import json
import logging
import math
import os
import tempfile
import threading
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

log = logging.getLogger("poco-hub.transit")

USER_AGENT = "linux-phonepod/1.0"
DAY_MAP = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


def _parse_gtfs_time(hhmmss: str) -> int | None:
    parts = (hhmmss or "").strip().split(":")
    if len(parts) != 3:
        return None
    try:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])
    except ValueError:
        return None


def _fmt_hhmm_from_sec(sec: int) -> str:
    sec_mod = sec % 86400
    h = sec_mod // 3600
    m = (sec_mod % 3600) // 60
    return f"{h:02d}:{m:02d}"


def _xy_m(lat: float, lon: float, ref_lat: float, ref_lon: float) -> tuple[float, float]:
    cos_lat = math.cos(math.radians(ref_lat))
    return (
        (lon - ref_lon) * cos_lat * 111320.0,
        (lat - ref_lat) * 111320.0,
    )


def estimate_delay_s(
    dep: dict[str, Any],
    veh: dict[str, Any],
    stops_coords: dict[str, list[float]],
    veh_sec_of_service_day: float,
) -> tuple[int | None, bool]:
    """Estimate live arrival delay in seconds from a GPS vehicle position.

    Returns (delay_s, passed). `passed` is True if the vehicle appears to have
    already departed past the target stop by > 120 m.
    """
    t_sid = dep.get("stop_id")
    t_coord = stops_coords.get(t_sid)
    vlat = veh.get("lat")
    vlon = veh.get("lon")
    if not t_coord or vlat is None or vlon is None:
        return None, False

    ref_lat, ref_lon = float(t_coord[0]), float(t_coord[1])
    vx, vy = _xy_m(float(vlat), float(vlon), ref_lat, ref_lon)

    prev_raw = dep.get("prev") or []
    pts: list[tuple[float, float, float]] = []
    for psid, psec in prev_raw:
        pc = stops_coords.get(psid)
        if pc:
            px, py = _xy_m(float(pc[0]), float(pc[1]), ref_lat, ref_lon)
            pts.append((px, py, float(psec)))
    target_sec = float(dep["dep_sec"])
    pts.append((0.0, 0.0, target_sec))

    if len(pts) < 2:
        return None, False

    # Check if vehicle has already passed the target stop along final approach heading
    p_last = pts[-2]
    dx_end = -p_last[0]
    dy_end = -p_last[1]
    len_end = math.hypot(dx_end, dy_end)
    if len_end > 1.0:
        along_past = (vx * dx_end + vy * dy_end) / len_end
        perp_past = abs(vx * (-dy_end) + vy * dx_end) / len_end
        if along_past > 120.0 and perp_past <= 350.0 and veh_sec_of_service_day >= target_sec - 120.0:
            return None, True

    # Project onto route polyline preceding the target stop
    best_dist = 1e9
    best_sched: float | None = None
    for i in range(len(pts) - 1):
        x1, y1, t1 = pts[i]
        x2, y2, t2 = pts[i + 1]
        dx, dy = x2 - x1, y2 - y1
        seg2 = dx * dx + dy * dy
        if seg2 < 1.0:
            continue
        u = ((vx - x1) * dx + (vy - y1) * dy) / seg2
        u = max(0.0, min(1.0, u))
        proj_x = x1 + u * dx
        proj_y = y1 + u * dy
        dist = math.hypot(vx - proj_x, vy - proj_y)
        if dist < best_dist:
            best_dist = dist
            best_sched = t1 + u * (t2 - t1)

    if best_sched is None or best_dist > 350.0:
        return None, False

    delay_s = int(round(veh_sec_of_service_day - best_sched))
    delay_s = max(-180, min(1800, delay_s))
    return delay_s, False


def _strip_date_prefix(trip_id: str) -> str:
    # Handle feeds that prefix trip_id with "YYYY-MM-DD:"
    if len(trip_id) > 11 and trip_id[4] == "-" and trip_id[7] == "-" and trip_id[10] == ":":
        return trip_id[11:]
    return trip_id


def parse_gtfs_zip(
    zip_path: str | Path,
    stop_ids: set[str],
    line_filter: set[str] | None = None,
    today: datetime.date | None = None,
) -> dict[str, Any]:
    """Parse a GTFS zip file into a compact JSON-serializable cache dict."""
    today = today or datetime.date.today()
    min_date = today - datetime.timedelta(days=1)
    max_date = today + datetime.timedelta(days=7)
    date_strs = [
        (min_date + datetime.timedelta(days=i)).strftime("%Y%m%d")
        for i in range((max_date - min_date).days + 1)
    ]

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())

        # 1. Active services for [yesterday .. today + 7 days]
        active_by_date: dict[str, set[str]] = {d: set() for d in date_strs}
        if "calendar.txt" in names:
            with zf.open("calendar.txt") as f:
                for row in csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig")):
                    sid = (row.get("service_id") or "").strip()
                    start = (row.get("start_date") or "").strip()
                    end = (row.get("end_date") or "").strip()
                    if not sid or not start or not end:
                        continue
                    for i, ds in enumerate(date_strs):
                        if start <= ds <= end:
                            d_obj = min_date + datetime.timedelta(days=i)
                            if (row.get(DAY_MAP[d_obj.weekday()]) or "0").strip() == "1":
                                active_by_date[ds].add(sid)

        if "calendar_dates.txt" in names:
            with zf.open("calendar_dates.txt") as f:
                for row in csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig")):
                    ds = (row.get("date") or "").strip()
                    if ds not in active_by_date:
                        continue
                    sid = (row.get("service_id") or "").strip()
                    ex = (row.get("exception_type") or "").strip()
                    if ex == "1":
                        active_by_date[ds].add(sid)
                    elif ex == "2":
                        active_by_date[ds].discard(sid)

        relevant_services = set().union(*active_by_date.values())

        # 2. Routes
        routes: dict[str, str] = {}
        if "routes.txt" in names:
            with zf.open("routes.txt") as f:
                for row in csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig")):
                    rid = (row.get("route_id") or "").strip()
                    short = (row.get("route_short_name") or row.get("route_long_name") or rid).strip()
                    if rid:
                        routes[rid] = short

        # 3. Trips (filtered to active services & optional line filter)
        trip_meta: dict[str, tuple[str, str, str]] = {}  # trip_id -> (line, headsign, service_id)
        if "trips.txt" in names:
            with zf.open("trips.txt") as f:
                for row in csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig")):
                    svc = (row.get("service_id") or "").strip()
                    if svc not in relevant_services:
                        continue
                    rid = (row.get("route_id") or "").strip()
                    line = routes.get(rid, rid)
                    if line_filter and line.upper() not in line_filter:
                        continue
                    tid = (row.get("trip_id") or "").strip()
                    if tid:
                        trip_meta[tid] = (line, (row.get("trip_headsign") or "").strip(), svc)

        # 4. Fast single streaming pass over stop_times.txt (csv.reader + integer indices)
        departures: list[dict[str, Any]] = []
        needed_stops: set[str] = set(stop_ids)
        cur_trip = ""
        tail: collections.deque[tuple[str, int]] = collections.deque(maxlen=8)

        if "stop_times.txt" in names:
            with zf.open("stop_times.txt") as f:
                rdr = csv.reader(io.TextIOWrapper(f, encoding="utf-8-sig"))
                header = next(rdr, None)
                if header:
                    col = {name.strip(): idx for idx, name in enumerate(header)}
                    i_trip = col.get("trip_id", -1)
                    i_stop = col.get("stop_id", -1)
                    i_dep = col.get("departure_time", -1)
                    i_arr = col.get("arrival_time", -1)
                    if i_trip >= 0 and i_stop >= 0 and (i_dep >= 0 or i_arr >= 0):
                        for row in rdr:
                            tid = row[i_trip]
                            meta = trip_meta.get(tid)
                            if meta is None:
                                continue
                            sid = row[i_stop]
                            raw_t = row[i_dep] if i_dep >= 0 and row[i_dep] else (row[i_arr] if i_arr >= 0 else "")
                            dep_sec = _parse_gtfs_time(raw_t)
                            if dep_sec is None:
                                continue
                            if tid != cur_trip:
                                cur_trip = tid
                                tail.clear()
                            if sid in stop_ids:
                                line, headsign, svc = meta
                                prev_list = [[ps, pt] for ps, pt in tail]
                                for ps, _ in tail:
                                    needed_stops.add(ps)
                                departures.append({
                                    "trip_id": tid,
                                    "service_id": svc,
                                    "stop_id": sid,
                                    "line": line,
                                    "headsign": headsign,
                                    "dep_sec": dep_sec,
                                    "prev": prev_list,
                                })
                            tail.append((sid, dep_sec))

        # 5. Stop coordinates only for target + preceding stops
        stops_coords: dict[str, list[float]] = {}
        if "stops.txt" in names:
            with zf.open("stops.txt") as f:
                for row in csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig")):
                    sid = (row.get("stop_id") or "").strip()
                    if sid not in needed_stops:
                        continue
                    try:
                        stops_coords[sid] = [
                            round(float(row["stop_lat"]), 6),
                            round(float(row["stop_lon"]), 6),
                        ]
                    except (KeyError, TypeError, ValueError):
                        pass

    return {
        "saved_at": int(time.time()),
        "stop_ids": sorted(stop_ids),
        "active_services": {k: sorted(v) for k, v in active_by_date.items()},
        "stops": stops_coords,
        "departures": departures,
    }


class TransitTracker:
    """Thread-safe GTFS static schedule + optional live GPS delay tracker."""

    def __init__(self) -> None:
        self.gtfs_url = os.environ.get("TRANSIT_GTFS_URL", "").strip()
        self.vehicles_url = os.environ.get("TRANSIT_VEHICLES_URL", "").strip()
        raw_stops = os.environ.get("TRANSIT_STOP_IDS", "").strip()
        self.stop_ids = {s.strip() for s in raw_stops.split(",") if s.strip()}
        self.label = os.environ.get("TRANSIT_STOP_LABEL", "").strip() or (
            ", ".join(sorted(self.stop_ids)) if self.stop_ids else "Departures"
        )
        raw_lines = os.environ.get("TRANSIT_LINES", "").strip()
        self.line_filter = {s.strip().upper() for s in raw_lines.split(",") if s.strip()} or None
        self.max_rows = max(1, min(10, int(os.environ.get("TRANSIT_MAX_ROWS", "5"))))
        self.cache_path = Path(
            os.environ.get("TRANSIT_CACHE_PATH", str(Path.home() / ".cache/poco-hub/transit-cache.json"))
        )

        self._lock = threading.Lock()
        self._cache: dict[str, Any] | None = None
        self._etag = ""
        self._last_modified = ""
        self._status = "syncing" if self.configured else "off"
        self._last_sync_attempt = 0.0
        self._load_cache()

    @property
    def configured(self) -> bool:
        return bool(self.gtfs_url and self.stop_ids)

    def _load_cache(self) -> None:
        if not self.configured or not self.cache_path.exists():
            return
        try:
            data = json.loads(self.cache_path.read_text(encoding="utf-8"))
            if sorted(data.get("stop_ids") or []) == sorted(self.stop_ids):
                with self._lock:
                    self._cache = data
                    self._etag = str(data.get("etag") or "")
                    self._last_modified = str(data.get("last_modified") or "")
                    self._status = "ok"
                log.info(
                    "Transit cache loaded: %d departures, %d stops",
                    len(data.get("departures") or []),
                    len(data.get("stops") or {}),
                )
        except Exception as exc:
            log.warning("Transit cache load failed: %s", exc)

    def cache_age_s(self) -> float:
        with self._lock:
            if not self._cache:
                return 1e9
            saved_at = float(self._cache.get("saved_at") or 0)
        return max(0.0, time.time() - saved_at)

    def sync_gtfs(self, force: bool = False) -> bool:
        if not self.configured:
            return False
        if not force and self.cache_age_s() < 18 * 3600:
            return True

        self._last_sync_attempt = time.monotonic()
        with self._lock:
            if self._cache is None:
                self._status = "syncing"

        hdrs = {"User-Agent": USER_AGENT}
        if not force and self._cache is not None:
            if self._etag:
                hdrs["If-None-Match"] = self._etag
            elif self._last_modified:
                hdrs["If-Modified-Since"] = self._last_modified

        try:
            req = urllib.request.Request(self.gtfs_url, headers=hdrs, method="GET")
            with urllib.request.urlopen(req, timeout=90) as resp:
                new_etag = resp.headers.get("ETag") or ""
                new_lm = resp.headers.get("Last-Modified") or ""
                with tempfile.NamedTemporaryFile(suffix=".zip", delete=True) as tf:
                    while True:
                        chunk = resp.read(1 << 20)
                        if not chunk:
                            break
                        tf.write(chunk)
                    tf.flush()
                    data = parse_gtfs_zip(tf.name, self.stop_ids, line_filter=self.line_filter)
            data["etag"] = new_etag
            data["last_modified"] = new_lm
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.cache_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
            os.replace(tmp, self.cache_path)
            with self._lock:
                self._cache = data
                self._etag = new_etag
                self._last_modified = new_lm
                self._status = "ok"
            log.info(
                "Transit GTFS synced: %d departures, %d stops (cache %.1f KB)",
                len(data["departures"]),
                len(data["stops"]),
                self.cache_path.stat().st_size / 1024.0,
            )
            return True
        except urllib.error.HTTPError as exc:
            if exc.code == 304:
                with self._lock:
                    if self._cache is not None:
                        self._cache["saved_at"] = int(time.time())
                        self._status = "ok"
                log.info("Transit GTFS unchanged (304)")
                return True
            log.warning("Transit GTFS HTTP error: %s", exc)
        except Exception as exc:
            log.warning("Transit GTFS sync failed: %s", exc)

        with self._lock:
            if self._cache is None:
                self._status = "error"
        return False

    def fetch_vehicles(self) -> dict[str, dict[str, Any]]:
        if not self.vehicles_url:
            return {}
        try:
            req = urllib.request.Request(
                self.vehicles_url,
                headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
                method="GET",
            )
            with urllib.request.urlopen(req, timeout=6.0) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            positions = raw.get("positions") if isinstance(raw, dict) else raw
            if not isinstance(positions, list):
                return {}
            indexed: dict[str, dict[str, Any]] = {}
            for pos in positions:
                if not isinstance(pos, dict):
                    continue
                tid = str(pos.get("trip_id") or "").strip()
                if not tid:
                    continue
                indexed[tid] = pos
                bare = _strip_date_prefix(tid)
                if bare != tid and bare not in indexed:
                    indexed[bare] = pos
            return indexed
        except Exception as exc:
            log.debug("Transit vehicles fetch failed: %s", exc)
            return {}

    def get_departures(
        self,
        now_dt: datetime.datetime | None = None,
        vehicles: dict[str, dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        if not self.configured:
            return {
                "configured": False,
                "label": "",
                "updated_at": None,
                "live_count": 0,
                "status": "off",
                "departures": [],
            }

        with self._lock:
            cache = self._cache
            status = self._status

        if cache is None:
            return {
                "configured": True,
                "label": self.label,
                "updated_at": None,
                "live_count": 0,
                "status": status,
                "departures": [],
            }

        now_dt = now_dt or datetime.datetime.now().astimezone()
        now_ts = now_dt.timestamp()
        if vehicles is None:
            vehicles = self.fetch_vehicles()

        active_services: dict[str, list[str]] = cache.get("active_services") or {}
        stops_coords: dict[str, list[float]] = cache.get("stops") or {}
        all_deps: list[dict[str, Any]] = cache.get("departures") or []

        # Build active service sets for yesterday (post-midnight GTFS times >= 24:00), today, and tomorrow
        day_svcs: list[tuple[datetime.date, set[str]]] = []
        for offset in (-1, 0, 1):
            d = now_dt.date() + datetime.timedelta(days=offset)
            ds = d.strftime("%Y%m%d")
            day_svcs.append((d, set(active_services.get(ds) or [])))

        rows: list[dict[str, Any]] = []
        live_count = 0
        for d, svcs in day_svcs:
            if not svcs:
                continue
            midnight_dt = datetime.datetime.combine(d, datetime.time.min).astimezone()
            midnight_ts = midnight_dt.timestamp()
            ds_dash = d.strftime("%Y-%m-%d")

            for dep in all_deps:
                if dep["service_id"] not in svcs:
                    continue
                sched_ts = midnight_ts + float(dep["dep_sec"])
                if sched_ts < now_ts - 600.0 or sched_ts > now_ts + 5400.0:
                    continue

                delay_s: int | None = None
                is_live = False
                tid = dep["trip_id"]
                veh = vehicles.get(f"{ds_dash}:{tid}") or vehicles.get(tid) or vehicles.get(_strip_date_prefix(tid))
                if veh is not None:
                    v_ts_raw = veh.get("timestamp")
                    v_ts: float | None = None
                    if isinstance(v_ts_raw, (int, float)):
                        v_ts = float(v_ts_raw)
                    elif isinstance(v_ts_raw, str):
                        try:
                            v_ts = datetime.datetime.fromisoformat(v_ts_raw.replace("Z", "+00:00")).timestamp()
                        except ValueError:
                            v_ts = None
                    if v_ts is not None and abs(now_ts - v_ts) <= 240.0:
                        veh_sec_of_day = v_ts - midnight_ts
                        delay_s, passed = estimate_delay_s(dep, veh, stops_coords, veh_sec_of_day)
                        if passed:
                            continue
                        if delay_s is not None:
                            is_live = True

                eta_ts = sched_ts + (delay_s if delay_s is not None else 0)
                if eta_ts < now_ts - 45.0 or eta_ts > now_ts + 5400.0:
                    continue
                if is_live:
                    live_count += 1
                in_min = max(0, int(round((eta_ts - now_ts) / 60.0)))
                delay_min = int(round((delay_s or 0) / 60.0)) if is_live else 0
                rows.append({
                    "line": dep["line"],
                    "headsign": dep["headsign"],
                    "eta_ts": int(round(eta_ts)),
                    "in_min": in_min,
                    "sched_hhmm": _fmt_hhmm_from_sec(int(dep["dep_sec"])),
                    "live": is_live,
                    "delay_min": delay_min,
                })

        rows.sort(key=lambda r: r["eta_ts"])
        return {
            "configured": True,
            "label": self.label,
            "updated_at": int(now_ts),
            "live_count": live_count,
            "status": "ok",
            "departures": rows[: self.max_rows],
        }

    def spoken_summary(self, limit: int = 3) -> str:
        if not self.configured:
            return "Transit departures aren't configured yet."
        data = self.get_departures()
        deps = (data.get("departures") or [])[:limit]
        if not deps:
            return f"No upcoming departures from {self.label} in the next 90 minutes."
        parts = []
        for d in deps:
            when = "now" if d["in_min"] <= 1 else f"in {d['in_min']} minutes"
            tag = "" if d["live"] else " scheduled"
            parts.append(f"line {d['line']} to {d['headsign']} {when}{tag}")
        return f"Next from {self.label}: " + ", ".join(parts) + "."
