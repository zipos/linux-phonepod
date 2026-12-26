"""Tool schemas and executors for poco-hub's local LFM3-Omni-2B voice assistant."""

from __future__ import annotations

import datetime
import html
import json
import logging
import math
import os
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from typing import Any, Callable

log = logging.getLogger("poco-hub.tools")

USER_AGENT = (
    "Mozilla/5.0 (X11; Linux aarch64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0 Safari/537.36"
)
WIKI_USER_AGENT = "poco-hub/1.0 (https://github.com/zipos/linux-phonepod)"

WEATHER_LABELS = {
    "partlycloudy": "partly cloudy",
    "clear-night": "clear",
    "lightning-rainy": "stormy",
    "pouring": "heavy rain",
    "windy-variant": "windy",
}

WMO_CODES = {
    0: "clear",
    1: "mainly clear",
    2: "partly cloudy",
    3: "overcast",
    45: "foggy",
    48: "freezing fog",
    51: "light drizzle",
    53: "drizzle",
    55: "heavy drizzle",
    56: "freezing drizzle",
    57: "heavy freezing drizzle",
    61: "light rain",
    63: "rainy",
    65: "heavy rain",
    66: "freezing rain",
    67: "heavy freezing rain",
    71: "light snow",
    73: "snowy",
    75: "heavy snow",
    77: "snow grains",
    80: "light rain showers",
    81: "rain showers",
    82: "heavy rain showers",
    85: "light snow showers",
    86: "heavy snow showers",
    95: "thunderstorm",
    96: "thunderstorm with hail",
    99: "severe thunderstorm",
}

WEEKDAYS = {
    "monday": 0,
    "mon": 0,
    "tuesday": 1,
    "tue": 1,
    "tues": 1,
    "wednesday": 2,
    "wed": 2,
    "thursday": 3,
    "thu": 3,
    "thur": 3,
    "thurs": 3,
    "friday": 4,
    "fri": 4,
    "saturday": 5,
    "sat": 5,
    "sunday": 6,
    "sun": 6,
}

LOCAL_LOCATION_WORDS = {"", "home", "here", "local", "outside", "my room", "bedroom", "current"}

NON_CURRENT_WEATHER_RE = re.compile(
    r"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
    r"tomorrow|forecast|week|weekend|tonight|rain|snow|next|later|"
    r"in\s+(?!my\s+room\b|here\b|home\b|outside\b)\w+|"
    r"for\s+(?!today\b|now\b|here\b|home\b)\w+|"
    r"at\s+(?!home\b)\w+)\b",
    re.IGNORECASE,
)

ACTION_TOOLS = {"control_light", "set_timer", "cancel_timer", "set_display_mode", "ask_hermes_agent"}
INFO_TOOLS = {"web_search", "get_weather", "wikipedia_lookup", "calculate", "get_room_status"}

TOOL_STATUS_LABELS = {
    "web_search": "Searching the web...",
    "get_weather": "Checking weather...",
    "wikipedia_lookup": "Looking up Wikipedia...",
    "calculate": "Calculating...",
    "get_room_status": "Checking room status...",
    "ask_hermes_agent": "Asking local Hermes Agent...",
}

LLM_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web for current events, news, live facts, prices, people, sports, or anything you are unsure about.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Concise search query."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather or multi-day forecast for home or any city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {"type": "string", "description": "City name, or empty for home."},
                    "day": {"type": "string", "description": "today, tomorrow, weekday name (e.g. Monday), weekend, or week."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "wikipedia_lookup",
            "description": "Look up a concise encyclopedia summary for a person, place, concept, or historical event.",
            "parameters": {
                "type": "object",
                "properties": {
                    "topic": {"type": "string"},
                },
                "required": ["topic"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluate math expressions or unit conversions (e.g. '17 knots to km/h', '72 degF to degC', 'sqrt(2) * 100').",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string"},
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_room_status",
            "description": "Get room light state, next alarm, timers, phone battery, sunrise/sunset, focus mode, and display battery/RAM.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "control_light",
            "description": "Control the bedroom light (on, off, toggle, or set brightness 1-100).",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["on", "off", "toggle"]},
                    "brightness_pct": {"type": "integer", "minimum": 1, "maximum": 100},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_timer",
            "description": "Set a countdown timer in seconds.",
            "parameters": {
                "type": "object",
                "properties": {
                    "seconds": {"type": "integer", "minimum": 1, "maximum": 86400},
                    "label": {"type": "string"},
                },
                "required": ["seconds"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "cancel_timer",
            "description": "Cancel all active timers.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_display_mode",
            "description": "Set the room display brightness mode (auto, dim, or bright).",
            "parameters": {
                "type": "object",
                "properties": {
                    "mode": {"type": "string", "enum": ["auto", "dim", "bright"]},
                },
                "required": ["mode"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ask_hermes_agent",
            "description": "Delegate to the local Hermes Agent for saved memory/notes, todos, or advanced Home Assistant tasks.",
            "parameters": {
                "type": "object",
                "properties": {
                    "request": {"type": "string"},
                },
                "required": ["request"],
            },
        },
    },
]


def humanize_weather(state: str) -> str:
    if not state:
        return "unknown"
    key = state.strip().lower()
    return WEATHER_LABELS.get(key, key.replace("-", " "))


def is_current_local_weather_query(normalized_text: str) -> bool:
    """True only when the user is asking for current weather at home right now."""
    if not re.search(r"\b(?:weather|temperature\s+outside|how\s+(?:cold|hot|warm)\s+is\s+it)\b", normalized_text):
        return False
    return not bool(NON_CURRENT_WEATHER_RE.search(normalized_text))


def _truncate(text: str, limit: int) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(". ", 1)
    if len(cut) == 2 and len(cut[0]) >= limit // 2:
        return cut[0].strip() + "."
    return text[: limit - 3].rsplit(" ", 1)[0].strip() + "..."


def _http_get_json(url: str, headers: dict[str, str] | None = None, timeout: float = 6.0) -> Any:
    hdrs = {"Accept": "application/json", "User-Agent": WIKI_USER_AGENT}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, headers=hdrs, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


WEATHER_QUERY_RE = re.compile(
    r"\b(?:weather|forecast|temperature|rain|raining|snow|snowing|umbrella)\b",
    re.IGNORECASE,
)
INDOOR_TEMP_RE = re.compile(r"\b(?:room|indoor|inside|cpu|battery|phone|display)\s+temp(?:erature)?\b", re.IGNORECASE)
_LOC_STOP_TAIL_RE = re.compile(
    r"\s+(?:(?:for|on)\s+(?:the\s+)?)?(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
    r"this\s+weekend|next\s+weekend|weekend|this\s+week|next\s+week|week|"
    r"tomorrow|today|tonight|now|not\s+today|right\s+now|please).*$",
    re.IGNORECASE,
)
_LOC_IGNORE_SET = {"", "home", "here", "local", "outside", "my room", "bedroom", "today", "tomorrow", "tonight", "now", "week", "weekend", "the weekend", "the week"}


def parse_weather_query(text: str) -> tuple[str, str] | None:
    """Deterministically extract (location, day) from weather/forecast questions."""
    s = re.sub(r"[?!.,;]+", " ", (text or "").strip())
    s = re.sub(r"\s+", " ", s)
    if not s or not WEATHER_QUERY_RE.search(s) or INDOOR_TEMP_RE.search(s):
        return None

    low = s.lower()
    day = "today"
    if re.search(r"\btomorrow\b", low):
        day = "tomorrow"
    elif re.search(r"\bweekend\b", low):
        day = "weekend"
    elif re.search(r"\b(?:this\s+week|next\s+week|week|forecast)\b", low) and not re.search(
        r"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", low
    ):
        day = "week"
    elif re.search(r"\btonight\b", low):
        day = "tonight"
    else:
        for wname in (
            "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
        ):
            if re.search(rf"\b{wname}\b", low):
                day = wname
                break

    loc = ""
    lm = re.search(r"\b(?:in|for|at)\s+([A-Za-z][A-Za-z\s-]{1,35})", s, re.IGNORECASE)
    if lm:
        cand = lm.group(1).strip()
        cand = _LOC_STOP_TAIL_RE.sub("", cand).strip(" -")
        if cand.lower() not in _LOC_IGNORE_SET and cand.lower() not in WEEKDAYS:
            loc = cand

    return (loc, day)


# ---- Web Search (Brave API / SearXNG optional; DDG Instant Answer + Google News RSS + Wikipedia default) ----
def parse_google_news_rss(xml_text: str, max_results: int = 4) -> list[tuple[str, str]]:
    """Parse Google News RSS XML into (title, short_date) pairs."""
    if not xml_text:
        return []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []

    results: list[tuple[str, str]] = []
    for item in root.findall(".//item"):
        title = re.sub(r"\s+", " ", (item.findtext("title") or "")).strip()
        if not title:
            continue
        pub_raw = (item.findtext("pubDate") or "").strip()
        # Keep concise date like "22 Dec 2026"
        dm = re.search(r"(\d{1,2}\s+[A-Za-z]{3}\s+\d{4})", pub_raw)
        pub_short = dm.group(1) if dm else pub_raw[:16]
        results.append((html.unescape(title), pub_short))
        if len(results) >= max_results:
            break
    return results


def _google_news_rss(query: str, max_results: int = 4) -> list[tuple[str, str]]:
    q = urllib.parse.urlencode({"q": query, "hl": "en-US", "gl": "US", "ceid": "US:en"})
    req = urllib.request.Request(
        f"https://news.google.com/rss/search?{q}",
        headers={"User-Agent": USER_AGENT, "Accept": "application/xml,text/xml"},
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=6.0) as resp:
        xml_text = resp.read().decode("utf-8", errors="ignore")
    return parse_google_news_rss(xml_text, max_results=max_results)


def _searxng_search(query: str, base_url: str, max_results: int = 4) -> list[tuple[str, str]]:
    q = urllib.parse.urlencode({"q": query, "format": "json"})
    data = _http_get_json(f"{base_url.rstrip('/')}/search?{q}", timeout=6.0)
    items: list[tuple[str, str]] = []
    for r in data.get("results") or []:
        title = str(r.get("title") or "").strip()
        content = re.sub(r"<[^>]+>", "", str(r.get("content") or "")).strip()
        if title:
            items.append((html.unescape(title), html.unescape(content)))
        if len(items) >= max_results:
            break
    return items


def _format_search_results(items: list[tuple[str, str]], limit: int = 850) -> str:
    lines = []
    total = 0
    for title, snippet in items:
        entry = f"{title}: {snippet}" if snippet else title
        if total + len(entry) + 1 > limit and lines:
            break
        lines.append(entry)
        total += len(entry) + 1
    return "\n".join(lines)[:limit].strip()


def _brave_search(query: str, api_key: str, max_results: int = 4) -> list[tuple[str, str]]:
    q = urllib.parse.urlencode({"q": query, "count": max_results})
    data = _http_get_json(
        f"https://api.search.brave.com/res/v1/web/search?{q}",
        headers={"X-Subscription-Token": api_key, "Accept-Encoding": "identity"},
        timeout=6.0,
    )
    items: list[tuple[str, str]] = []
    for r in (data.get("web") or {}).get("results") or []:
        title = str(r.get("title") or "").strip()
        desc = re.sub(r"<[^>]+>", "", str(r.get("description") or "")).strip()
        if title:
            items.append((html.unescape(title), html.unescape(desc)))
        if len(items) >= max_results:
            break
    return items


def _ddg_instant_answer(query: str) -> str:
    q = urllib.parse.urlencode({"q": query, "format": "json", "no_html": "1", "skip_disambig": "1"})
    data = _http_get_json(f"https://api.duckduckgo.com/?{q}", timeout=5.0)
    abstract = str(data.get("AbstractText") or data.get("Abstract") or "").strip()
    if abstract:
        heading = str(data.get("Heading") or "").strip()
        return _truncate(f"{heading}: {abstract}" if heading else abstract, 600)
    answer = str(data.get("Answer") or "").strip()
    if answer:
        return _truncate(answer, 350)
    return ""


def web_search(query: str) -> str:
    """Search the web using official/zero-CAPTCHA backends: Brave -> SearXNG -> DDG Instant + Google News RSS -> Wikipedia."""
    query = (query or "").strip()
    if not query:
        return "No search query provided."

    brave_key = os.environ.get("BRAVE_API_KEY", "").strip()
    if brave_key:
        try:
            items = _brave_search(query, brave_key)
            if items:
                return _format_search_results(items)
        except Exception as exc:
            log.warning("Brave Search failed: %s", exc)

    searx_url = os.environ.get("SEARXNG_URL", "").strip()
    if searx_url:
        try:
            items = _searxng_search(query, searx_url)
            if items:
                return _format_search_results(items)
        except Exception as exc:
            log.warning("SearXNG search failed: %s", exc)

    parts: list[str] = []
    try:
        instant = _ddg_instant_answer(query)
        if instant:
            parts.append(instant)
    except Exception as exc:
        log.debug("DDG Instant Answer failed: %s", exc)

    try:
        news_items = _google_news_rss(query, max_results=4)
        if news_items:
            headlines = "; ".join(f"{t} ({d})" if d else t for t, d in news_items)
            parts.append(f"Recent headlines: {headlines}")
    except Exception as exc:
        log.warning("Google News RSS failed: %s", exc)

    if parts:
        return _truncate("\n".join(parts), 850)

    wiki = wikipedia_lookup(query)
    if wiki and not wiki.startswith("Couldn't"):
        return wiki
    return "I couldn't fetch web search results right now."


# ---- Wikipedia ----
def wikipedia_lookup(topic: str) -> str:
    topic = (topic or "").strip()
    if not topic:
        return "No topic provided."
    try:
        q = urllib.parse.urlencode(
            {"action": "query", "list": "search", "srsearch": topic, "format": "json", "srlimit": 1}
        )
        data = _http_get_json(f"https://en.wikipedia.org/w/api.php?{q}", timeout=6.0)
        hits = (data.get("query") or {}).get("search") or []
        if not hits:
            return f"Couldn't find a Wikipedia article for {topic}."
        title = str(hits[0].get("title") or "").strip()
        if not title:
            return f"Couldn't find a Wikipedia article for {topic}."
        slug = urllib.parse.quote(title.replace(" ", "_"), safe="()_-.,'")
        summary = _http_get_json(
            f"https://en.wikipedia.org/api/rest_v1/page/summary/{slug}",
            timeout=6.0,
        )
        extract = str(summary.get("extract") or "").strip()
        if not extract:
            snippet = re.sub(r"<[^>]+>", "", str(hits[0].get("snippet") or "")).strip()
            extract = html.unescape(snippet)
        return _truncate(f"{title}: {extract}", 700)
    except Exception as exc:
        log.warning("Wikipedia lookup failed for %r: %s", topic, exc)
        return "Couldn't reach Wikipedia right now."


# ---- Weather (HA daily forecast + Open-Meteo fallback/other cities) ----
def select_forecast_dates(day: str, today: datetime.date | None = None) -> list[datetime.date]:
    today = today or datetime.date.today()
    s = (day or "today").strip().lower()
    if s in ("", "now", "current", "today", "tonight"):
        return [today]
    if s in ("tomorrow", "tmrw"):
        return [today + datetime.timedelta(days=1)]
    if s == "weekend":
        wd = today.weekday()
        sat_delta = (5 - wd) % 7
        if wd == 6:  # Sunday -> today only
            return [today]
        sat = today + datetime.timedelta(days=sat_delta)
        return [sat, sat + datetime.timedelta(days=1)]
    if s in ("week", "forecast", "next days", "this week", "7 days"):
        return [today + datetime.timedelta(days=i) for i in range(5)]

    for name, idx in WEEKDAYS.items():
        if re.search(rf"\b{name}\b", s):
            delta = (idx - today.weekday()) % 7
            if delta == 0 and ("next" in s):
                delta = 7
            return [today + datetime.timedelta(days=delta)]

    # Try ISO or natural date parsing via dateutil
    try:
        from dateutil import parser as dt_parser

        parsed = dt_parser.parse(s, fuzzy=True, default=datetime.datetime.combine(today, datetime.time()))
        d = parsed.date()
        if d < today and not re.search(r"\b20\d{2}\b", s):
            d = d.replace(year=today.year + 1)
        return [d]
    except Exception:
        return [today]


def format_forecast_entries(entries: list[dict[str, Any]], label_prefix: str, target_dates: list[datetime.date]) -> str:
    """Format normalized forecast dicts ({date, cond, high, low, precip_prob, precip, wind})."""
    by_date = {e["date"]: e for e in entries if e.get("date")}
    parts = []
    today = datetime.date.today()
    for d in target_dates:
        e = by_date.get(d)
        if not e:
            continue
        if d == today:
            day_lbl = "Today"
        elif d == today + datetime.timedelta(days=1):
            day_lbl = "Tomorrow"
        else:
            day_lbl = d.strftime("%A")
        cond = humanize_weather(str(e.get("cond") or "unknown"))
        hi = e.get("high")
        lo = e.get("low")
        temp_txt = ""
        if hi is not None and lo is not None:
            temp_txt = f"high {round(float(hi), 1)}°C, low {round(float(lo), 1)}°C"
        elif hi is not None:
            temp_txt = f"{round(float(hi), 1)}°C"
        extras = []
        if e.get("precip_prob") is not None and e["precip_prob"] > 0:
            extras.append(f"{int(e['precip_prob'])}% rain chance")
        elif e.get("precip") is not None and float(e["precip"]) > 0:
            extras.append(f"{round(float(e['precip']), 1)} mm precipitation")
        if e.get("wind") is not None:
            extras.append(f"wind {round(float(e['wind']))} km/h")
        desc = f"{day_lbl}: {cond}"
        if temp_txt:
            desc += f", {temp_txt}"
        if extras:
            desc += f", {', '.join(extras)}"
        parts.append(desc)
    if not parts:
        return ""
    return f"{label_prefix} " + "; ".join(parts) + "."


def _open_meteo_weather(location: str, day: str) -> str:
    try:
        q = urllib.parse.urlencode({"name": location, "count": 1, "language": "en", "format": "json"})
        geo = _http_get_json(f"https://geocoding-api.open-meteo.com/v1/search?{q}", timeout=6.0)
        res = (geo.get("results") or [])
        if not res:
            return f"Couldn't find weather location {location}."
        place = res[0]
        lat, lon = place["latitude"], place["longitude"]
        name = place.get("name") or location
        country = place.get("country") or ""
        loc_label = f"{name}, {country}:" if country else f"{name}:"
        tz = place.get("timezone") or "auto"

        fq = urllib.parse.urlencode({
            "latitude": lat,
            "longitude": lon,
            "current": "temperature_2m,weather_code,wind_speed_10m",
            "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max,wind_speed_10m_max",
            "timezone": tz,
            "forecast_days": 7,
        })
        fc = _http_get_json(f"https://api.open-meteo.com/v1/forecast?{fq}", timeout=6.0)
        s_day = (day or "today").strip().lower()
        target_dates = select_forecast_dates(day)
        daily = fc.get("daily") or {}
        times = daily.get("time") or []
        entries = []
        for i, ts in enumerate(times):
            try:
                d = datetime.date.fromisoformat(ts)
            except ValueError:
                continue
            code = (daily.get("weather_code") or [None] * len(times))[i]
            entries.append({
                "date": d,
                "cond": WMO_CODES.get(code, "unknown"),
                "high": (daily.get("temperature_2m_max") or [None] * len(times))[i],
                "low": (daily.get("temperature_2m_min") or [None] * len(times))[i],
                "precip_prob": (daily.get("precipitation_probability_max") or [None] * len(times))[i],
                "wind": (daily.get("wind_speed_10m_max") or [None] * len(times))[i],
            })

        cur = fc.get("current") or {}
        if s_day in ("", "now", "current", "today") and cur.get("temperature_2m") is not None:
            cur_cond = WMO_CODES.get(cur.get("weather_code"), "unknown")
            cur_txt = f"{loc_label} currently {round(float(cur['temperature_2m']), 1)}°C and {cur_cond}"
            today_entry = next((e for e in entries if e["date"] == datetime.date.today()), None)
            if today_entry and today_entry["high"] is not None and today_entry["low"] is not None:
                cur_txt += f" (high {round(float(today_entry['high']), 1)}°C, low {round(float(today_entry['low']), 1)}°C)"
            return cur_txt + "."

        formatted = format_forecast_entries(entries, loc_label, target_dates)
        return formatted or f"No forecast available for {name} on that date."
    except Exception as exc:
        log.warning("Open-Meteo failed for %r: %s", location, exc)
        return "Couldn't fetch weather forecast right now."


def get_weather(
    location: str = "",
    day: str = "today",
    ha_weather_fn: Callable[[str], str | None] | None = None,
) -> str:
    loc = (location or "").strip()
    is_local = loc.lower() in LOCAL_LOCATION_WORDS
    if is_local and ha_weather_fn is not None:
        ans = ha_weather_fn(day or "today")
        if ans:
            return ans
    if is_local:
        # Fallback if HA wasn't available
        return "Home weather isn't available right now."
    return _open_meteo_weather(loc, day or "today")


# ---- Calculator & Unit Conversion (lazy imports to keep idle RAM at 0) ----
_UNIT_ALIASES = [
    (r"\bkilometers?\s+per\s+hour\b", "km/h"),
    (r"\bkm\s+per\s+hour\b", "km/h"),
    (r"\bkph\b", "km/h"),
    (r"\bkmh\b", "km/h"),
    (r"\bmiles?\s+per\s+hour\b", "mph"),
    (r"\bmeters?\s+per\s+second\b", "m/s"),
    (r"\bdegrees?\s+celsius\b", "degC"),
    (r"\bdegrees?\s+fahrenheit\b", "degF"),
    (r"\bcelsius\b", "degC"),
    (r"\bfahrenheit\b", "degF"),
    (r"°\s*c\b", "degC"),
    (r"°\s*f\b", "degF"),
    (r"\bknots?\b", "knot"),
    (r"\bkts\b", "knot"),
]


def _normalize_unit(u: str) -> str:
    u = u.strip()
    for pat, repl in _UNIT_ALIASES:
        u = re.sub(pat, repl, u, flags=re.IGNORECASE)
    low = u.lower()
    if low == "c":
        return "degC"
    if low == "f":
        return "degF"
    if low == "k":
        return "kelvin"
    return u


_SAFE_SYMPY_LOCALS: dict[str, Any] = {}


def _get_sympy_locals() -> dict[str, Any]:
    global _SAFE_SYMPY_LOCALS
    if not _SAFE_SYMPY_LOCALS:
        import sympy

        _SAFE_SYMPY_LOCALS = {
            "sqrt": sympy.sqrt,
            "abs": sympy.Abs,
            "sin": sympy.sin,
            "cos": sympy.cos,
            "tan": sympy.tan,
            "asin": sympy.asin,
            "acos": sympy.acos,
            "atan": sympy.atan,
            "log": sympy.log,
            "ln": sympy.log,
            "exp": sympy.exp,
            "pi": sympy.pi,
            "e": sympy.E,
            "floor": sympy.floor,
            "ceiling": sympy.ceiling,
            "round": round,
        }
    return _SAFE_SYMPY_LOCALS


_UNIT_REGISTRY = None


def _get_ureg():
    global _UNIT_REGISTRY
    if _UNIT_REGISTRY is None:
        import pint

        _UNIT_REGISTRY = pint.UnitRegistry()
    return _UNIT_REGISTRY


def _fmt_number(val: float) -> str:
    if abs(val) >= 1e9 or (0 < abs(val) < 1e-4):
        return f"{val:.4g}"
    if abs(val - round(val)) < 1e-9:
        return str(int(round(val)))
    return f"{val:.2f}".rstrip("0").rstrip(".")


def calculate(expression: str) -> str:
    """Evaluate a math expression or unit conversion safely using lazy-loaded sympy/pint."""
    expr = (expression or "").strip()
    if not expr:
        return "No expression provided."
    if len(expr) > 160:
        return "Expression is too long."
    if "__" in expr or ";" in expr or "import" in expr.lower():
        return "Unsupported expression."

    # Check for unit conversion: "<number> <unit1> to/in/into <unit2>"
    cm = re.match(
        r"^\s*([+-]?\d+(?:\.\d+)?)\s*(.+?)\s+(?:to|in|into|as)\s+(.+?)\s*$",
        expr,
        re.IGNORECASE,
    )
    if cm:
        val_s, src_raw, dst_raw = cm.group(1), cm.group(2), cm.group(3)
        try:
            ureg = _get_ureg()
            src_u = _normalize_unit(src_raw)
            dst_u = _normalize_unit(dst_raw)
            q = ureg.Quantity(float(val_s), src_u).to(dst_u)
            unit_out = f"{q.units:~P}"
            # Friendly spoken names for degrees
            unit_out = unit_out.replace("°C", "degrees Celsius").replace("°F", "degrees Fahrenheit")
            return f"{val_s} {src_raw.strip()} is {_fmt_number(float(q.magnitude))} {unit_out}."
        except Exception as exc:
            log.debug("Unit conversion failed for %r: %s", expr, exc)
            return f"Couldn't convert {expr}."

    # Handle "X% of Y"
    pm = re.match(r"^\s*([+-]?\d+(?:\.\d+)?)\s*%\s+of\s+([+-]?\d+(?:\.\d+)?)\s*$", expr, re.IGNORECASE)
    if pm:
        a, b = float(pm.group(1)), float(pm.group(2))
        return f"{pm.group(1)}% of {pm.group(2)} is {_fmt_number(a / 100.0 * b)}."

    # Safe math evaluation via sympy
    sanitized = expr.replace("^", "**").replace("×", "*").replace("÷", "/")
    sanitized = re.sub(r"[^0-9a-zA-Z_+\-*/().,\s]", "", sanitized)
    if not sanitized.strip():
        return "Invalid math expression."
    if "**" in sanitized:
        # Guard against huge integer exponent DoS
        for em in re.finditer(r"\*\*\s*\(?([0-9]+)", sanitized):
            if int(em.group(1)) > 100:
                return "Exponent is too large."
    try:
        import sympy

        val = sympy.sympify(sanitized, locals=_get_sympy_locals(), evaluate=True)
        num = float(val.evalf())
        if math.isnan(num) or math.isinf(num):
            return "Result is undefined."
        return f"{expr} = {_fmt_number(num)}."
    except Exception as exc:
        log.debug("Math eval failed for %r: %s", expr, exc)
        return f"Couldn't calculate {expr}."


def execute_tool(
    name: str,
    args: dict[str, Any],
    *,
    user_text: str,
    hub: Any,
    ha_weather_fn: Callable[[str], str | None] | None = None,
) -> str:
    """Dispatch a single LLM tool call to its Python implementation."""
    if name == "web_search":
        return web_search(str(args.get("query") or user_text))
    if name == "get_weather":
        return get_weather(
            str(args.get("location") or ""),
            str(args.get("day") or "today"),
            ha_weather_fn=ha_weather_fn,
        )
    if name == "wikipedia_lookup":
        return wikipedia_lookup(str(args.get("topic") or user_text))
    if name == "calculate":
        return calculate(str(args.get("expression") or user_text))
    if name == "get_room_status":
        return hub.get_room_status_summary()
    if name == "control_light":
        _, msg = hub.control_light(args.get("action", "toggle"), args.get("brightness_pct"))
        return msg
    if name == "set_timer":
        return hub.add_timer(int(args.get("seconds", 60)), str(args.get("label") or "Timer"))
    if name == "cancel_timer":
        return hub.cancel_timers()
    if name == "set_display_mode":
        mode = str(args.get("mode") or "auto")
        hub.set_display_mode(mode)
        return f"Display set to {mode}."
    if name == "ask_hermes_agent":
        req_txt = str(args.get("request") or user_text)
        return hub._ask_hermes(req_txt)
    return f"Unknown tool: {name}"
