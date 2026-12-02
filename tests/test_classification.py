from types import SimpleNamespace

import pytest

from evaluate_video import acceptance_checks, event_metrics, score_alerts, validate_labels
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


@pytest.mark.parametrize("size", [0, 319, 400, 1312, True, "416"])
def test_ppe_rejects_invalid_inference_sizes(size):
    from modules.ppe_detector import validate_image_size

    with pytest.raises(ValueError, match="PPE image size"):
        validate_image_size(size)


def test_ppe_without_annotations_still_runs_at_configured_size():
    import numpy as np
    from modules.ppe_detector import PPEDetector

    class Model:
        names = {0: "NO-Hardhat"}

        def __call__(self, frame, *, imgsz, verbose):
            assert imgsz == 416
            return [SimpleNamespace(boxes=[SimpleNamespace(conf=[0.8], cls=[0], xyxy=[[2, 20, 30, 30]])])]

    detector = PPEDetector.__new__(PPEDetector)
    detector.model_available = True
    detector.model = Model()
    detector.image_size = 416
    detector.violation_classes = {"no-hardhat"}
    detector.confidence_threshold = 0.3
    frame = np.zeros((40, 40, 3), dtype=np.uint8)
    events, result = detector.process_frame(frame, annotate=False)
    assert result is frame and not frame.any()
    assert events[0]["class"] == "no-hardhat"


def test_acceptance_checks_fail_on_slow_processing_and_missing_label_coverage():
    score = score_alerts(
        [{"alert_type": "zone_intrusion", "frame_reference": 5}],
        [{"alert_type": "zone_intrusion", "start_frame": 5, "end_frame": 7}],
    )
    report = {
        "processing_fps": 3.2,
        "frame_latency_p95_ms": 350,
        "ppe_available": True,
        "evaluation": {"metrics": event_metrics(score), "alert_types": ["zone_intrusion", "possible_fall"]},
    }
    result = acceptance_checks(report, min_fps=3, max_p95_ms=300, min_precision=1, min_recall=1)
    assert not result["passed"]
    assert result["checks"]["processing_fps"]["passed"]
    assert not result["checks"]["frame_latency_p95_ms"]["passed"]
    assert result["checks"]["zone_intrusion.precision"]["passed"]
    assert result["checks"]["possible_fall.recall"]["measured"] is None
    assert not result["checks"]["possible_fall.recall"]["passed"]

    report["evaluation"]["alert_types"] = ["zone_intrusion"]
    assert acceptance_checks(report, min_fps=3, max_p95_ms=400, min_recall=1)["passed"]
    report["ppe_available"] = False
    assert not acceptance_checks(report, min_fps=3)["passed"]


def test_false_alert_rate_uses_clip_duration():
    report = {
        "frames": 1800, "source_fps": 30, "processing_fps": 4,
        "frame_latency_p95_ms": 300, "ppe_available": True,
        "evaluation": {"metrics": {"overall": {"unexpected": 1}}},
    }
    assert acceptance_checks(report, max_false_alerts_per_hour=60)["passed"]
    result = acceptance_checks(report, max_false_alerts_per_hour=59)
    assert result["checks"]["false_alerts_per_hour"]["measured"] == 60
    assert not result["passed"]


def test_ppe_label_does_not_match_an_alert_for_a_different_item():
    labels = [{"alert_type": "ppe_violation", "detection_class": "no-hardhat", "start_frame": 0, "end_frame": 20}]
    wrong = {"alert_type": "ppe_violation", "detection_class": "no-safety vest", "frame_reference": 5}
    correct = {**wrong, "detection_class": "no-hardhat", "frame_reference": 10}
    score = score_alerts([wrong, correct], validate_labels(labels))
    assert score["unexpected"] == [wrong]
    assert score["matched"][0]["detection_class"] == "no-hardhat"


def test_worker_crop_restores_frame_coordinates_without_mutating_source():
    import numpy as np
    from modules.ppe_detector import PPEDetector

    detector = PPEDetector.__new__(PPEDetector)

    def inspect(crop, *, annotate, raise_on_error):
        assert not annotate and raise_on_error
        assert crop.shape == (60, 50, 3)
        return [{"class": "no-hardhat", "bbox": (2, 3, 12, 14), "confidence": 0.8}], crop

    detector.process_frame = inspect
    frame = np.zeros((100, 120, 3), dtype=np.uint8)
    events = detector.detect_worker_crops(frame, [(20, 25, 60, 75), (0, 0, 4, 6)])
    assert events == [{"class": "no-hardhat", "bbox": [17, 23, 27, 34],
                      "confidence": 0.8, "view": "worker_crop"}]
    assert not frame.any()


def test_hardhat_export_requires_explicit_bare_head_and_merges_duplicates():
    import numpy as np
    from modules.hardhat_detector import bare_head_evidence

    predictions = np.array([
        [320, 320, 160, 480], [160, 160, 200, 220],
        [40, 40, 60, 60], [80, 80, 60, 60],
        [0.1, 0.2, 0.9, 0.1],  # hard hat
        [0.8, 0.7, 0.6, 0.2],  # bare head
    ])
    result = bare_head_evidence(predictions, 1, 0.3, (720, 1280, 3))
    assert len(result) == 1
    assert result[0]["class"] == "no-hardhat"
    assert result[0]["bbox"] == [600, 135, 680, 225]
    assert result[0]["confidence"] == 0.8


def test_class_scoped_evaluation_scores_only_selected_equipment():
    from evaluate_video import filter_alert_scope

    hardhat = {"alert_type": "ppe_violation", "detection_class": "no-hardhat"}
    vest = {"alert_type": "ppe_violation", "detection_class": "no-safety vest"}
    fall = {"alert_type": "possible_fall", "detection_class": "fall-detected"}
    events, labels = filter_alert_scope(
        [hardhat, vest, fall], [vest, hardhat], ["ppe_violation"], ["no-hardhat"],
    )
    assert events == labels == [hardhat]
    assert filter_alert_scope([hardhat, vest], [], detection_classes=["no-hardhat"]) == ([hardhat], [])


def test_tile_fallback_maps_and_merges_overlapping_person_boxes():
    import numpy as np
    from modules.person_detection import detect_people_in_tiles

    detections = iter(([42, 10, 58, 70], [2, 10, 18, 70]))

    def model(tile, *, imgsz, classes, conf, verbose):
        assert tile.shape == (80, 60, 3)
        assert (imgsz, classes, conf, verbose) == (512, [0], 0.3, False)
        return [SimpleNamespace(boxes=[
            SimpleNamespace(xyxy=np.array([next(detections)]), conf=np.array([0.8])),
        ])]

    frame = np.zeros((80, 100, 3), dtype=np.uint8)
    assert detect_people_in_tiles(frame, model, 512, 0, 0.3) == [[42, 10, 58, 70]]


def test_hardhat_confirmation_keeps_one_gap_without_combining_workers():
    from modules.ppe_detector import confirm_hardhat_evidence

    worker = ("1", "no-hardhat")
    other = ("2", "no-hardhat")
    hits = [{worker}, {other}, {worker}, {worker}, {worker}, {worker}]
    history = {}
    for frame, keys in enumerate(hits):
        history = confirm_hardhat_evidence(history, frame, keys, 5)
    assert history[worker] == [0, 2, 3, 4, 5]
    assert history[other] == [1]

    history = confirm_hardhat_evidence(history, 6, set(), 5)
    assert len(history[worker]) == 4
    history = confirm_hardhat_evidence(history, 12, {worker}, 5)
    assert history == {worker: [12]}


def test_fall_only_crops_filter_ppe_and_keep_fall_evidence():
    import numpy as np
    from modules.ppe_detector import PPEDetector

    detector = PPEDetector.__new__(PPEDetector)
    detector.process_frame = lambda frame, **kwargs: ([
        {"type": "ppe_violation", "bbox": [10, 10, 20, 20]},
        {"type": "possible_fall", "bbox": [10, 10, 20, 20]},
    ], frame)
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    boxes = [(0, 0, 50, 50)]
    assert len(detector.detect_worker_crops(frame, boxes)) == 2
    assert detector.detect_worker_crops(frame, boxes, fall_only=True) == [
        {"type": "possible_fall", "bbox": [10, 10, 20, 20], "view": "worker_crop"},
    ]


def test_hardhat_fallback_skips_when_no_worker_needs_evidence():
    from modules.ppe_detector import add_hardhat_fallback

    class UnusedModel:
        def detect(self, frame):
            pytest.fail("No extra inference needed")

    add_hardhat_fallback({}, {}, None, UnusedModel())
    existing = {("1", "no-hardhat"): {"confidence": 0.4}}
    add_hardhat_fallback(existing, {"1": {"bbox": [0, 0, 45, 110]}}, None, UnusedModel())
    assert existing == {("1", "no-hardhat"): {"confidence": 0.4}}


def test_hardhat_fallback_only_fills_unambiguous_uncovered_tracks():
    from modules.ppe_detector import add_hardhat_fallback

    def detection(bbox, confidence):
        return {"class": "no-hardhat", "bbox": bbox, "confidence": confidence}

    strongest = detection([76, 8, 91, 23], 0.75)

    class Fallback:
        def detect(self, frame):
            return [
                detection([8, 8, 23, 23], 0.99),   # already covered
                detection([49, 8, 53, 23], 0.98),  # overlaps both people
                detection([76, 8, 91, 23], 0.60),  # duplicate
                strongest,
                detection([110, 8, 125, 23], 0.9),  # no person
            ]

    people = {"1": {"bbox": [0, 0, 60, 100]}, "2": {"bbox": [45, 0, 100, 100]}}
    existing = {("1", "no-hardhat"): {"confidence": 0.4}}
    add_hardhat_fallback(existing, people, None, Fallback())
    assert existing == {
        ("1", "no-hardhat"): {"confidence": 0.4},
        ("2", "no-hardhat"): {**strongest, "view": "hardhat_fallback"},
    }
    assert "view" not in strongest


def test_video_suite_reports_unscored_alerts_and_checks_worker_coverage():
    from evaluate_suite import score_case

    helmet = {"alert_type": "ppe_violation", "detection_class": "no-hardhat", "frame_reference": 5}
    crowd = {"alert_type": "crowd", "frame_reference": 6}
    case = {"alert_types": ["ppe_violation"], "detection_classes": ["no-hardhat"],
            "labels": [{**helmet, "start_frame": 4, "end_frame": 8}], "min_frames_with_people": 5}
    report = {"events": [helmet, crowd], "frames": 10, "frames_with_people": 8, "processing_fps": 2}
    result = score_case(case, report)
    assert result["passed"] and len(result["matched"]) == 1
    assert result["alerts_by_type"] == {"ppe_violation": 1, "crowd": 1}
    assert result["events"] == [helmet, crowd]
    assert not score_case(case, {**report, "frames_with_people": 0})["passed"]
    assert not score_case({**case, "labels": []}, report)["passed"]


def test_video_suite_cannot_count_two_alerts_from_one_track_as_two_workers():
    from evaluate_suite import score_case

    label = {"alert_type": "ppe_violation", "detection_class": "no-hardhat", "start_frame": 0, "end_frame": 20}
    case = {"alert_types": ["ppe_violation"], "labels": [label, label], "distinct_tracks": True}
    events = [{"alert_type": "ppe_violation", "detection_class": "no-hardhat",
               "frame_reference": frame, "person_id": "1"} for frame in (5, 15)]
    report = {"events": events, "frames": 21, "frames_with_people": 21, "processing_fps": 3}
    result = score_case(case, report)
    assert not result["passed"] and len(result["missed"]) == len(result["unexpected"]) == 1
    events[1]["person_id"] = "2"
    assert score_case(case, report)["passed"]


def test_prepare_replay_preserves_source_and_rejects_invalid_ranges(tmp_path):
    from prepare_replays import prepare

    case = {
        "video": "original.avi",
        "source": {"path": "original.avi", "start_frame": 0, "end_frame": 2, "stride": 1},
    }
    source = tmp_path / "original.avi"
    source.write_bytes(b"original")
    with pytest.raises(ValueError, match="distinct"):
        prepare(case, tmp_path, tmp_path)
    assert source.read_bytes() == b"original"
    case["source"]["stride"] = 0
    with pytest.raises(ValueError, match="frame range"):
        prepare(case, tmp_path, tmp_path)


def test_fall_alert_dedup_requires_recent_spatial_match_and_disappeared_track():
    from modules.fall_alerts import RecentFallAlerts

    recent = RecentFallAlerts()
    old = {"bbox": [240, 525, 764, 719]}
    replacement = {"bbox": [356, 468, 871, 719]}
    different = {"bbox": [0, 0, 80, 120]}
    recent.record("0", old["bbox"], 1.6)
    assert recent.is_duplicate("1", {"1": replacement}, 2)
    assert not recent.is_duplicate("1", {"0": old, "1": replacement}, 2)
    assert not recent.is_duplicate("1", {"1": different}, 2)
    assert not recent.is_duplicate("0", {"0": old}, 2)
    assert not recent.is_duplicate("1", {"1": replacement}, 4)


def test_alert_scoring_reassigns_overlapping_general_and_specific_windows():
    general = {"alert_type": "ppe_violation", "start_frame": 1, "end_frame": 10}
    specific = {**general, "detection_class": "no-hardhat", "end_frame": 12}
    hat = {"alert_type": "ppe_violation", "detection_class": "no-hardhat", "frame_reference": 4}
    vest = {**hat, "detection_class": "no-safety vest", "frame_reference": 6}
    score = score_alerts([vest, hat], [general, specific])
    assert len(score["matched"]) == 2
    assert not score["missed"] and not score["unexpected"]

def test_small_heads_restore_coordinates_and_keep_one_box_per_head():
    import numpy as np
    from modules.hardhat_detector import small_head_tiles

    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    original = {"bbox": [85, 45, 95, 55], "confidence": 0.7}
    other = {"bbox": [20, 10, 30, 18], "confidence": 0.6}
    crops = iter([[], [], [], [
        {"bbox": [5, 5, 15, 15], "confidence": 0.9},  # existing head
        other, other,  # one new head
        {"bbox": [0, 20, 5, 28], "confidence": 0.9},  # crop boundary
        {"bbox": [40, 5, 50, 40], "confidence": 0.9},  # large head
        {"bbox": [50, 10, 60, 18], "confidence": 0.49},
    ]])
    results = small_head_tiles(frame, [original], lambda image: next(crops), 0.5)
    assert results == [original, {**other, "bbox": [100, 50, 110, 58], "view": "hardhat_tile"}]

def test_image_benchmark_counts_repeated_boxes_and_negative_images(tmp_path):
    import cv2
    import numpy as np
    from types import SimpleNamespace
    from evaluate_hardhat import evaluate_images

    assert cv2.imwrite(str(tmp_path / "frame.png"), np.zeros((20, 40, 3), dtype=np.uint8))
    head = {"label": "head", "bounding_box": [0, 0, 0.5, 0.5]}
    rows = [{"filepath": "frame.png", "ground_truth": {"detections": labels}}
            for labels in ([head], [])]
    box = {"bbox": [0, 0, 20, 10], "confidence": 0.8}
    detector = SimpleNamespace(detect=lambda frame: [box, box])
    assert evaluate_images(rows, tmp_path, detector) == {
        "images": 2, "matched_heads": 1, "extra_boxes": 3, "missed_heads": 0,
        "negative_images": 1, "negative_images_flagged": 1,
    }

def test_worker_crops_batch_and_map_to_original_frame():
    import numpy as np
    from modules.hardhat_detector import worker_head_evidence

    inputs = []

    def infer(image):
        inputs.append(image.shape)
        return [
            {"bbox": [51, 8, 268, 312], "confidence": 0.9},
            {"bbox": [319, 88, 322, 164], "confidence": 0.9},
        ]

    results = worker_head_evidence(np.zeros((200, 200, 3), dtype=np.uint8),
                                   [(20, 20, 32, 60), (120, 20, 132, 60)], infer, 0.4)
    assert inputs == [(640, 640, 3)]
    assert len(results) == 1
    assert results[0]["view"] == "hardhat_worker_crop"
    assert results[0]["bbox"] == [18, 16, 33, 37]
