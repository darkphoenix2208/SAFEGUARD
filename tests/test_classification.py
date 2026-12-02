from types import SimpleNamespace

import pytest

from evaluate_video import event_metrics, score_alerts, validate_labels
from modules.posture_classifier import PostureClassifier
from modules.ppe_detector import associate_evidence


@pytest.mark.parametrize(("points", "visibility", "aspect", "expected"), [
    ([(0.4, 0.2), (0.4, 0.45), (0.4, 0.65), (0.4, 0.88)], 1, 0.6, "Standing"),
    ([(0.4, 0.2), (0.4, 0.45), (0.65, 0.45), (0.65, 0.8)], 1, 0.6, "Sitting"),
    ([(0.15, 0.5), (0.4, 0.52), (0.6, 0.53), (0.8, 0.54)], 1, 1.5, "Lying"),
    ([(0.15, 0.5), (0.4, 0.52), (0.6, 0.53), (0.8, 0.54)], 0.2, 1.5, "Unknown"),
    ([(0.2, 0.2), (0.5, 0.25), (0.5, 0.55), (0.5, 0.9)], 1, 1, "Unknown"),
])
def test_posture_requires_visible_and_consistent_geometry(points, visibility, aspect, expected):
    landmarks = [SimpleNamespace(x=0, y=0, visibility=0)] * 33
    for index, (x, y) in zip((11, 23, 25, 27), points):
        landmarks[index] = SimpleNamespace(x=x, y=y, visibility=visibility)
    assert PostureClassifier.analyze_pose_landmarks(landmarks, aspect) == expected


def test_ppe_uses_clear_overlaps_and_keeps_only_strongest_evidence():
    people = {1: {"bbox": (0, 0, 80, 150)}, 2: {"bbox": (50, 0, 140, 150)}}
    evidence = {"class": "no-hardhat", "bbox": (5, 5, 35, 40), "confidence": 0.7}
    duplicate = {**evidence, "confidence": 0.9}
    ambiguous = {**evidence, "bbox": (55, 5, 75, 40), "confidence": 0.99}
    unsupported = {**evidence, "bbox": (135, 5, 180, 40)}
    assert associate_evidence([ambiguous, evidence, duplicate, unsupported], people) == {
        (1, "no-hardhat"): duplicate,
    }


def test_event_metrics_count_duplicates_and_validate_label_bounds():
    labels = [{"alert_type": "zone_intrusion", "start_frame": 5, "end_frame": 10}]
    events = [{"alert_type": "zone_intrusion", "frame_reference": frame} for frame in (6, 7)]
    score = score_alerts(events, validate_labels(labels, 12))
    metrics = event_metrics(score)
    assert metrics["by_type"]["zone_intrusion"]["precision"] == 0.5
    assert metrics["overall"]["recall"] == 1
    assert event_metrics(score_alerts([], []))["overall"]["recall"] is None
    with pytest.raises(ValueError, match="beyond"):
        validate_labels(labels, 10)
