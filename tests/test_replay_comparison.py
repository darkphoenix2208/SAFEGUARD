from copy import deepcopy
from unittest import TestCase

from compare_replays import compare


class ReplayComparisonTest(TestCase):
    def setUp(self):
        self.report = {
            "manifest_sha256": "same", "environment": {"device": "cpu"}, "configuration": {},
            "cases": [{"name": "zone", "frames": 12, "missed": [{}], "unexpected": [],
                       "processing_fps": 10.0, "frame_latency_p95_ms": 115}],
        }

    def test_reports_quality_and_timing_changes_together(self):
        candidate = deepcopy(self.report)
        candidate["cases"][0].update(missed=[], processing_fps=9.5)
        self.assertEqual(compare(self.report, candidate)["cases"][0]["delta"], {
            "missed_events": -1, "unexpected_alerts": 0, "processing_fps": -0.5,
            "frame_latency_p95_ms": 0,
        })

    def test_rejects_incomparable_reports(self):
        candidate = deepcopy(self.report)
        candidate["environment"]["device"] = "other"
        with self.assertRaisesRegex(ValueError, "environment"):
            compare(self.report, candidate)
