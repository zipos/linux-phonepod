"""Unit tests for tools.py: calculator, unit conversions, weather routing/parsing, and Google News RSS parser."""

from __future__ import annotations

import datetime
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from tools import (
    calculate,
    format_forecast_entries,
    humanize_weather,
    is_current_local_weather_query,
    parse_google_news_rss,
    parse_weather_query,
    select_forecast_dates,
)


class TestTools(unittest.TestCase):
    def test_humanize_weather(self) -> None:
        self.assertEqual(humanize_weather("partlycloudy"), "partly cloudy")
        self.assertEqual(humanize_weather("clear-night"), "clear")
        self.assertEqual(humanize_weather("pouring"), "heavy rain")
        self.assertEqual(humanize_weather("rainy"), "rainy")

    def test_weather_fast_path_routing(self) -> None:
        self.assertTrue(is_current_local_weather_query("what is the weather"))
        self.assertTrue(is_current_local_weather_query("how cold is it"))
        self.assertTrue(is_current_local_weather_query("temperature outside"))

        self.assertFalse(is_current_local_weather_query("what is going to be the weather on monday"))
        self.assertFalse(is_current_local_weather_query("weather tomorrow"))
        self.assertFalse(is_current_local_weather_query("weather in tokyo"))
        self.assertFalse(is_current_local_weather_query("weather forecast for the weekend"))
        self.assertFalse(is_current_local_weather_query("will it rain tonight"))
        self.assertFalse(is_current_local_weather_query("weather in london"))

    def test_parse_weather_query(self) -> None:
        self.assertEqual(parse_weather_query("What is the weather in Tokyo tomorrow?"), ("Tokyo", "tomorrow"))
        self.assertEqual(parse_weather_query("What is going to be the weather on Monday?"), ("", "monday"))
        self.assertEqual(parse_weather_query("Weather in New York for the weekend"), ("New York", "weekend"))
        self.assertEqual(parse_weather_query("Will it rain tonight?"), ("", "tonight"))
        self.assertIsNone(parse_weather_query("Tell me a short joke"))
        self.assertIsNone(parse_weather_query("What is the room temperature?"))
        self.assertIsNone(parse_weather_query("What is the battery temperature?"))

    def test_select_forecast_dates(self) -> None:
        sat = datetime.date(2026, 12, 26)  # Saturday
        self.assertEqual(select_forecast_dates("today", today=sat), [sat])
        self.assertEqual(select_forecast_dates("tomorrow", today=sat), [datetime.date(2026, 12, 27)])
        self.assertEqual(select_forecast_dates("monday", today=sat), [datetime.date(2026, 12, 28)])
        self.assertEqual(len(select_forecast_dates("week", today=sat)), 5)

    def test_format_forecast_entries(self) -> None:
        today = datetime.date.today()
        mon = today + datetime.timedelta(days=2)
        entries = [
            {"date": mon, "cond": "rainy", "high": 5.0, "low": 1.7, "precip": 1.8, "wind": 19.8},
        ]
        out = format_forecast_entries(entries, "Home forecast:", [mon])
        self.assertIn("rainy", out)
        self.assertIn("5.0°C", out)
        self.assertIn("1.7°C", out)

    def test_calculate_math_and_units(self) -> None:
        self.assertIn("31.48", calculate("17 knots to km/h"))
        self.assertIn("22.22", calculate("72 degF to degC"))
        self.assertIn("317.5", calculate("(1450 * 0.19) + 42"))
        self.assertIn("141.42", calculate("sqrt(2) * 100"))
        self.assertIn("25", calculate("10% of 250"))
        # Safety checks
        self.assertIn("Unsupported", calculate("__import__('os').system('id')"))
        self.assertIn("too large", calculate("2 ** 9999999"))

    def test_parse_google_news_rss(self) -> None:
        sample_xml = """<?xml version="1.0" encoding="UTF-8"?>
        <rss version="2.0"><channel>
          <item>
            <title>SpaceX Starship Flight 16 live updates - Space</title>
            <pubDate>Tue, 22 Dec 2026 19:50:02 GMT</pubDate>
          </item>
          <item>
            <title>Falcon 9 launches 27 Starlink satellites - Spaceflight Now</title>
            <pubDate>Sat, 26 Dec 2026 16:07:23 GMT</pubDate>
          </item>
        </channel></rss>
        """
        results = parse_google_news_rss(sample_xml, max_results=4)
        self.assertEqual(len(results), 2)
        self.assertIn("Starship Flight 16", results[0][0])
        self.assertEqual(results[0][1], "22 Dec 2026")
        self.assertEqual(results[1][1], "26 Dec 2026")

    def test_parse_google_news_rss_invalid_returns_empty(self) -> None:
        self.assertEqual(parse_google_news_rss("<broken"), [])


if __name__ == "__main__":
    unittest.main()
