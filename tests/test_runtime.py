from modules.centroid_tracker import CentroidTracker
from modules.config_loader import get_config
from modules.line_counter import LineCounter
from modules.zone_analyzer import IDRelinker
from modules.zone_events import ZoneDwell


def test_crossing_and_return():
    counter = LineCounter((10, 50), (90, 50))
    for y in (40, 60, 40):
        counter.update({"1": {"centroid": (50, y)}})
    assert (counter.entry_count, counter.exit_count) == (1, 1)


def test_simultaneous_track_expiry():
    tracker = CentroidTracker(max_disappeared=1)
    tracker.update([[0, 0, 10, 10], [400, 0, 410, 10]])
    assert tracker.update([]) == {}
    assert len(tracker.update([[900, 0, 910, 10]])) == 1


def test_returning_worker_and_neighbour():
    relinker = IDRelinker()
    one = {"centroid": (50, 50)}
    relinker.remap({1: one}, 0)
    relinker.remap({}, 0.1)
    assert len(relinker.remap({2: one, 1: one}, 0.2)) == 2


def test_zone_requires_continuous_observations():
    config = get_config("cam_01")
    assert config["confidence_threshold"] == 0.30
    zone = ZoneDwell(config["zone_intrusion"])
    for frame in range(35):
        result = zone.update({1: (25, 50), 2: (95, 50)}, 100, 100, frame / 30)
    assert result[1][2] and 2 not in result
    zone.update({}, 100, 100, 2)
    assert zone.update({1: (25, 50)}, 100, 100, 3)[1] == (0, 1, False)

def test_failed_live_capture_is_reopened_on_next_read():
    from modules.video_source import VideoSource

    class Capture:
        def __init__(self, works):
            self.works = works
            self.closed = False

        def isOpened(self):
            return True

        def read(self):
            return (True, "fresh frame") if self.works else (False, None)

        def release(self):
            self.closed = True

    first, second = Capture(False), Capture(True)
    captures = iter((first, second))
    source = VideoSource("0", open_capture=lambda index: next(captures))
    assert source.read() == (False, None)
    assert first.closed
    assert source.read() == (True, "fresh frame")


def test_email_failure_keeps_the_recorded_alert(tmp_path):
    from threading import Event
    from modules.alert_system import AlertSystem
    from modules.email_notifications import EmailNotifications

    attempted = Event()

    def failing_sender(record):
        assert record["alert_type"] == "manual"
        attempted.set()
        raise OSError("test provider is offline")

    notifications = EmailNotifications(failing_sender)
    path = tmp_path / "alerts.jsonl"
    alerts = AlertSystem(log_file=path, notifications=notifications)
    alerts.fire("manual", "Test")
    assert attempted.wait(timeout=2)
    notifications._queue.join()
    assert notifications.status()["failed"] == 1
    assert path.read_text(encoding="utf8").count("\n") == 1
    assert alerts.get_recent()[0]["message"] == "Test"


def test_log_failure_does_not_consume_cooldown(tmp_path):
    import pytest
    from modules.alert_system import AlertSystem

    blocked_path = tmp_path / "blocked"
    blocked_path.mkdir()
    alerts = AlertSystem(log_file=blocked_path)
    with pytest.raises(OSError):
        alerts.fire("manual", "First attempt")
    alerts.log_file = tmp_path / "alerts.jsonl"
    assert alerts.fire("manual", "Retry") is not None
    assert alerts.fire("manual", "Duplicate") is None

def test_incident_replay_review_and_delete(tmp_path):
    import numpy as np
    from modules.incidents import IncidentStore

    path = tmp_path / "incidents.sqlite3"
    store = IncidentStore(path)
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    zone = [[0, 0], [1, 0], [1, 1], [0, 1]]
    store.append(1, frame, zone, {}, [])
    store.append(2, frame, zone, {}, [{"person_id": "7", "zone": {"name": "Loading bay"}}])
    incident = store.list()[0]
    key = incident["id"]
    assert [f["offset"] for f in store.frames(key)] == [-1, 0]
    assert store.review(key, "confirmed", "Worker remained inside")
    store.append(5, frame, zone, {}, [])
    reopened = IncidentStore(path)
    assert [f["offset"] for f in reopened.frames(key)] == [-1, 0, 3]
    assert reopened.list()[0]["verdict"] == "confirmed"
    assert reopened.delete(key)
    assert reopened.frames(key) is None


def test_zone_editor_rejects_crossings_and_persists_version(tmp_path):
    import pytest
    from modules.zone_settings import load_zone, save_zone

    path = tmp_path / "zones.json"
    proposed = {"name": "Loading bay", "dwell_threshold_sec": 2,
                "danger_zone_norm": [[0, 0], [1, 1], [0, 1], [1, 0]]}
    with pytest.raises(ValueError):
        save_zone(path, "cam_01", proposed)
    proposed["danger_zone_norm"] = [[0, 0], [1, 0], [1, 1], [0, 1]]
    saved = save_zone(path, "cam_01", proposed)
    assert load_zone(path, "cam_01") == saved
    assert load_zone(path, "cam_02")["version"] == "default"


def test_dwell_comparison_recovers_brief_occlusion():
    from evaluate_zone import evaluate

    result = evaluate()["summary"]
    assert result["immediate"]["detected"] == 2
    assert result["immediate"]["false"] == 16
    assert result["dwell"] == {"detected": 2, "missed": 0, "false": 0, "duplicates": 0}

def test_live_capture_delivers_latest_frame_under_backpressure():
    from threading import Event
    from modules.video_source import LatestVideoSource

    produced = Event()
    release = Event()

    class Camera:
        frame = 0

        def isOpened(self):
            return True

        def read(self):
            self.frame += 1
            if self.frame > 3:
                produced.set()
                release.wait(2)
                return False, None
            return True, self.frame

        def release(self):
            pass

    source = LatestVideoSource("0", open_capture=lambda index: Camera())
    source.start()
    try:
        assert produced.wait(1)
        assert source.read() == (True, 3)
        assert source.dropped_frames == 2
        assert source.last_capture_time is not None
    finally:
        release.set()
        source.stop()


def test_parallel_camera_sources_stop_independently():
    from threading import Event
    from modules.video_source import LatestVideoSource

    class Capture:
        def __init__(self, name, released):
            self.name = name
            self.released = released

        def isOpened(self):
            return True

        def read(self):
            self.released.wait(.01)
            return True, self.name

        def release(self):
            self.released.set()

    first_released = Event()
    second_released = Event()
    first = LatestVideoSource("0", open_capture=lambda _: Capture("first", first_released))
    second = LatestVideoSource("1", open_capture=lambda _: Capture("second", second_released))
    first.start()
    second.start()
    try:
        assert first.read() == (True, "first")
        assert second.read() == (True, "second")
        first.stop()
        assert first_released.is_set()
        assert not second_released.is_set()
        assert second.read() == (True, "second")
    finally:
        first.stop()
        second.stop()


def test_zone_rejects_boundary_that_touches_itself():
    import pytest
    from modules.zone_settings import validate_zone

    with pytest.raises(ValueError, match="cannot touch"):
        validate_zone({
            "name": "Loading bay",
            "dwell_threshold_sec": 1,
            "danger_zone_norm": [[0, 0], [1, 0], [1, 1], [.5, 0], [0, 1]],
        })


def test_failed_finalization_does_not_carry_evidence_into_next_segment(tmp_path):
    import sqlite3

    import numpy as np
    import pytest
    from modules.incidents import IncidentStore

    store = IncidentStore(tmp_path / "incidents.sqlite3")
    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    zone = [[0, 0], [1, 0], [1, 1], [0, 1]]
    store.append(1, image, zone, {}, [{"incident_id": "old", "person_id": "1"}])

    from unittest.mock import patch
    with patch.object(store, "_save", side_effect=sqlite3.OperationalError("disk unavailable")):
        with pytest.raises(sqlite3.OperationalError):
            store.end_capture()

    store.append(2, image, zone, {}, [{"incident_id": "new", "person_id": "2"}])
    assert [frame["offset"] for frame in store.frames("new")] == [0]


def test_occluded_zone_track_needs_enough_visible_time_and_resets_on_exit():
    zone = ZoneDwell({
        "danger_zone_norm": [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]],
        "dwell_threshold_sec": 0.5,
        "min_consec_frames": 3,
        "occlusion_grace_sec": 0.5,
    })
    inside = {1: (50, 50)}
    zone.update(inside, 100, 100, 0)
    zone.update(inside, 100, 100, 0.25)
    assert zone.update({}, 100, 100, 0.375) == {}
    assert zone.update(inside, 100, 100, 0.5)[1] == (0.25, 3, False)
    assert zone.update(inside, 100, 100, 0.75)[1] == (0.5, 4, True)
    assert zone.update({1: (90, 90)}, 100, 100, 0.875) == {}
    assert zone.update(inside, 100, 100, 1)[1] == (0, 1, False)


def test_latest_camera_source_reopens_after_disconnect():
    from threading import Event
    from modules.video_source import LatestVideoSource

    disconnected = Event()
    opened = Event()

    class Capture:
        def __init__(self, replacement):
            self.replacement = replacement
            self.closed = False
            self.sent = False

        def isOpened(self):
            return True

        def read(self):
            if not self.sent:
                self.sent = True
                return True, "recovered" if self.replacement else "before outage"
            if not self.replacement:
                disconnected.wait(2)
                return False, None
            opened.wait(2)
            return False, None

        def release(self):
            self.closed = True

    first, second = Capture(False), Capture(True)
    captures = iter((first, second))
    source = LatestVideoSource("0", open_capture=lambda index: next(captures, second))
    source.start()
    try:
        assert source.read() == (True, "before outage")
        disconnected.set()
        assert source.read() == (False, None)
        assert first.closed
        assert source.read() == (True, "recovered")
    finally:
        opened.set()
        source.stop()
    assert second.closed


def test_motion_beyond_gate_never_counts():
    counter = LineCounter((10, 50), (90, 50))
    for x in (5, 95):
        for y in (40, 50, 60, 40):
            counter.update({x: {"centroid": (x, y)}})
    assert (counter.entry_count, counter.exit_count) == (0, 0)


def test_gate_crossing_with_on_line_observations_and_return():
    counter = LineCounter((50, 10), (50, 90))
    for x in (60, 50, 49, 40, 50, 60):
        counter.update({1: {"centroid": (x, 35)}})
    assert (counter.entry_count, counter.exit_count) == (1, 1)


def test_walking_around_gate_permits_second_entry():
    counter = LineCounter((10, 50), (90, 50))
    for point in [(40, 40), (40, 60), (95, 60), (95, 40), (40, 40), (40, 60)]:
        counter.update({1: {"centroid": point}})
    assert counter.get_counts() == {"entries": 2, "exits": 0, "net": 2}


def test_diagonal_gate_touch_and_retreat_does_not_count():
    counter = LineCounter((10, 10), (90, 90))
    for point in [(50, 40), (50, 50), (50, 40), (50, 60), (51, 61)]:
        counter.update({1: {"centroid": point}})
    assert counter.get_counts() == {"entries": 1, "exits": 0, "net": 1}


def test_gate_pause_longer_than_history_window():
    counter = LineCounter((10, 50), (90, 50))
    for y in [40] + [50] * 100 + [60, 60]:
        counter.update({1: {"centroid": (50, y)}})
    assert counter.get_counts() == {"entries": 1, "exits": 0, "net": 1}
