# -*- coding: utf-8 -*-
"""
tests/test_id_relinker.py

Unit tests for IDRelinker in modules/zone_analyzer.py.

Tests:
  PASS-1  (positive case): track disappears, new track appears within 100px
          and within 2s -> should be re-linked to same canonical ID ->
          dwell timer carries over.

  PASS-2  (positive case edge): new track at exactly 99px, just under 1.9s ->
          still within thresholds -> should relink.

  FAIL-1  (negative case - too far): new track appears 150px away within
          2s -> should NOT relink -> new canonical ID assigned -> dwell reset.

  FAIL-2  (negative case - too late): new track appears at 50px but after
          2.5s -> should NOT relink -> ghost evicted -> dwell reset.

  FAIL-3  (negative case - two separate people): two ghosts present, new
          track closer to ghost-B than ghost-A, should relink to ghost-B
          only, ghost-A remains separate.
"""

import sys
import os

# Allow running from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from modules.zone_analyzer import IDRelinker


class MockDwellTracker:
    def __init__(self, relinker: IDRelinker):
        self.relinker = relinker
        self.dwell: dict = {}  # canonical_id -> cumulative seconds
        self.video_time: float = 0.0  # Current video timestamp in seconds

    def tick(self, raw_detections: dict, frame_duration_s: float = 1/30):
        """Feed a frame's raw detections and accumulate dwell time."""
        remapped = self.relinker.remap(raw_detections, self.video_time)
        for canon_id in remapped:
            self.dwell[canon_id] = self.dwell.get(canon_id, 0.0) + frame_duration_s
        self.video_time += frame_duration_s
        return remapped


def test_pass_1_within_thresholds():
    """TEST PASS-1: within 100px, within 2s -> relink, dwell carries over"""
    relinker = IDRelinker(spatial_threshold_px=100, time_window_s=2.0)
    tracker = MockDwellTracker(relinker)

    for _ in range(5):
        tracker.tick({1: {'centroid': (500, 500)}})

    dwell_before_drop = tracker.dwell.get(1, 0.0)
    tracker.tick({})

    # raw_id=2 appears at (550, 520) - ~72px away within 0.033s
    remapped = tracker.tick({2: {'centroid': (550, 520)}})
    canon_ids = list(remapped.keys())

    assert canon_ids == [1], f"Expected canon_ids=[1], got {canon_ids}"
    assert 2 not in tracker.dwell, "Canonical ID 2 should not exist"
    assert tracker.dwell.get(1, 0) > dwell_before_drop, "Dwell did not accumulate"


def test_pass_2_edge_thresholds():
    """TEST PASS-2: edge of threshold (99px, 1.9s) -> should still relink"""
    relinker = IDRelinker(spatial_threshold_px=100, time_window_s=2.0)
    tracker = MockDwellTracker(relinker)

    for _ in range(3):
        tracker.tick({10: {'centroid': (200, 200)}})

    tracker.tick({})  # drop

    # Simulate 1.9s passing (57 frames @ 30fps) - just under 2.0s window
    for _ in range(57):
        tracker.tick({})

    # 99px away from (200,200)
    remapped = tracker.tick({11: {'centroid': (270, 270)}})
    canon_ids = list(remapped.keys())

    assert 10 in canon_ids, f"Expected canon_id 10 in {canon_ids}"
    assert 11 not in tracker.dwell, "New raw_id should not have created canon 11"


def test_fail_1_too_far():
    """TEST FAIL-1: too far (150px) -> should NOT relink"""
    relinker = IDRelinker(spatial_threshold_px=100, time_window_s=2.0)
    tracker = MockDwellTracker(relinker)

    for _ in range(3):
        tracker.tick({20: {'centroid': (300, 300)}})

    tracker.tick({})  # drop

    # 150px away: (300+106, 300+106)
    remapped = tracker.tick({21: {'centroid': (406, 406)}})
    canon_ids = list(remapped.keys())

    assert 20 not in canon_ids, "Old track should not be matched when too far"
    assert 21 in canon_ids, "New canonical ID should be registered"
    assert tracker.dwell.get(21, 0) < tracker.dwell.get(20, 0), "Dwell should not be transferred"


def test_fail_2_too_late():
    """TEST FAIL-2: too late (>2s) -> ghost evicted, should NOT relink"""
    relinker = IDRelinker(spatial_threshold_px=100, time_window_s=2.0)
    tracker = MockDwellTracker(relinker)

    for _ in range(3):
        tracker.tick({30: {'centroid': (400, 400)}})

    tracker.tick({})  # drop

    # Simulate 2.5s passing (75 frames @ 30fps) - exceeds 2.0s window
    for _ in range(75):
        tracker.tick({})

    remapped = tracker.tick({31: {'centroid': (435, 435)}})
    canon_ids = list(remapped.keys())

    assert 30 not in canon_ids, "Expired ghost should not be matched"
    assert 31 in canon_ids, "New canonical ID should be registered"


def test_fail_3_two_ghosts():
    """TEST FAIL-3: two ghosts present, new track links to closest only"""
    relinker = IDRelinker(spatial_threshold_px=100, time_window_s=2.0)
    tracker = MockDwellTracker(relinker)

    for _ in range(3):
        tracker.tick({
            40: {'centroid': (100, 100)},
            41: {'centroid': (700, 700)},
        })

    tracker.tick({})  # both drop

    # New track appears at (130,130) -> 42px from ghost-40, 805px from ghost-41
    remapped = tracker.tick({42: {'centroid': (130, 130)}})
    canon_ids = list(remapped.keys())

    assert 40 in canon_ids and 41 not in canon_ids, f"Expected 40 only, got {canon_ids}"
    assert 41 in relinker.ghost_tracks, "Ghost 41 should still be in ghost buffer"


if __name__ == "__main__":
    test_pass_1_within_thresholds()
    print("[OK] test_pass_1_within_thresholds")
    test_pass_2_edge_thresholds()
    print("[OK] test_pass_2_edge_thresholds")
    test_fail_1_too_far()
    print("[OK] test_fail_1_too_far")
    test_fail_2_too_late()
    print("[OK] test_fail_2_too_late")
    test_fail_3_two_ghosts()
    print("[OK] test_fail_3_two_ghosts")
    print("All IDRelinker tests passed!")
