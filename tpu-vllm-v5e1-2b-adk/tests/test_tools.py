"""Offline tests of the agent's tools (no model, no server)."""

import datetime
import os
import sys
import unittest
from zoneinfo import ZoneInfo

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "agents")
)
from hello_gemma.agent import (
    get_current_time,
    get_time_difference,
    get_weather,
    resolve_timezone,
)  # noqa: E402


class Tools(unittest.TestCase):
    def test_aliases_resolve(self):
        self.assertEqual(resolve_timezone("NYC"), "America/New_York")
        self.assertEqual(resolve_timezone("Europe/Lisbon"), "Europe/Lisbon")
        self.assertIsNone(resolve_timezone("Atlantis"))

    def test_time_report(self):
        r = get_current_time("Tokyo")
        self.assertEqual(r["status"], "success")
        self.assertRegex(r["report"], r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}")
        self.assertEqual(get_current_time("Atlantis")["status"], "error")

    def test_weather_has_no_data(self):
        self.assertEqual(get_weather("Paris")["status"], "error")

    def test_difference_matches_offsets(self):
        now = datetime.datetime.now(datetime.timezone.utc)
        tokyo = now.astimezone(ZoneInfo("Asia/Tokyo")).utcoffset()
        la = now.astimezone(ZoneInfo("America/Los_Angeles")).utcoffset()
        want = (tokyo - la).total_seconds() / 3600
        self.assertEqual(
            get_time_difference("Tokyo", "Los Angeles")["hours_ahead"], want
        )
        self.assertEqual(
            get_time_difference("Los Angeles", "Tokyo")["hours_ahead"], -want
        )
        self.assertEqual(get_time_difference("Tokyo", "Atlantis")["status"], "error")


if __name__ == "__main__":
    unittest.main()
