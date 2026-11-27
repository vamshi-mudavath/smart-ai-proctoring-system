"""Unit tests for the scoring rules (no camera or models needed).

Run from the project folder:  python -m unittest discover tests
"""
import csv
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from proctor.config import ProctorConfig          # noqa: E402
from proctor.monitor import ViolationMonitor      # noqa: E402
from proctor.objects import Detection, violations_from  # noqa: E402


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class MonitorTests(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.cfg = ProctorConfig()
        self.mon = ViolationMonitor("Test User", self.cfg, clock=self.clock)

    def tick(self, active, seconds=0.1):
        self.clock.t += seconds
        return self.mon.observe(set(active))

    def test_single_noisy_frame_is_ignored(self):
        self.tick({"phone"})
        self.tick(set())
        self.assertEqual(self.mon.score, 0)

    def test_violation_confirmed_after_consecutive_frames(self):
        for _ in range(self.cfg.confirm_frames):
            new = self.tick({"phone"})
        self.assertEqual(len(new), 1)
        self.assertEqual(self.mon.score, self.cfg.weights["phone"])

    def test_tab_switch_counts_immediately(self):
        new = self.tick({"tab_switch"})
        self.assertEqual([v.kind for v in new], ["tab_switch"])

    def test_cooldown_prevents_double_counting(self):
        for _ in range(20):                       # 2 seconds of continuous phone
            self.tick({"phone"})
        self.assertEqual(self.mon.score, self.cfg.weights["phone"])
        for _ in range(40):                       # 4 more seconds -> past the 5 s cooldown
            self.tick({"phone"})
        self.assertEqual(self.mon.score, 2 * self.cfg.weights["phone"])

    def test_auto_termination_at_threshold(self):
        while not self.mon.terminated:
            self.tick({"identity_mismatch"}, seconds=self.cfg.cooldown_seconds)
        self.assertGreaterEqual(self.mon.score, self.cfg.termination_threshold)
        self.assertEqual(self.tick({"phone"}), [])  # nothing counted after termination

    def test_risk_levels(self):
        self.assertEqual(self.mon.risk_level, "Low")
        self.mon.score = self.cfg.termination_threshold // 2
        self.assertEqual(self.mon.risk_level, "Medium")
        self.mon.score = self.cfg.termination_threshold - 1
        self.assertEqual(self.mon.risk_level, "High")

    def test_log_file_has_timestamped_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            mon = ViolationMonitor("Log User", self.cfg, Path(tmp), clock=self.clock)
            self.clock.t += 1
            mon.observe({"tab_switch"})
            with open(mon.log_path, encoding="utf-8") as f:
                rows = list(csv.reader(f))
            self.assertEqual(rows[0][:3], ["timestamp", "candidate", "violation"])
            self.assertEqual(rows[1][1:3], ["Log User", "tab_switch"])
            self.assertRegex(rows[1][0], r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}")


class RuleTests(unittest.TestCase):
    def test_camera_rules(self):
        phone = Detection("phone", 0.9, (0, 0, 1, 1))
        book = Detection("book", 0.8, (0, 0, 1, 1))
        person = Detection("person", 0.9, (0, 0, 1, 1))
        self.assertEqual(violations_from(1, [person], True), set())
        self.assertEqual(violations_from(0, [], None), {"no_face"})
        self.assertEqual(violations_from(2, [], None), {"multiple_faces"})
        self.assertEqual(violations_from(1, [person, person], None), {"multiple_faces"})
        self.assertEqual(violations_from(1, [phone, book], True), {"phone", "book"})
        self.assertEqual(violations_from(1, [], False), {"identity_mismatch"})


if __name__ == "__main__":
    unittest.main()
