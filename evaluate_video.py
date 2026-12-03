"""Run the dashboard detector on a clip and optionally score labeled alerts."""
import argparse
from collections import Counter, deque
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from statistics import median
from math import ceil, isfinite

import cv2

from modules.ppe_detector import validate_crop_limit, validate_image_size
from modules.zone_settings import validate_zone


def score_alerts(events, labels):
    """Find the largest one-to-one assignment of alerts to compatible windows."""
    events = sorted(events, key=lambda event: event["frame_reference"])
    labels = sorted(labels, key=lambda label: (label["end_frame"], "detection_class" not in label))
    windows_by_type = {}
    for index, label in enumerate(labels):
        windows_by_type.setdefault(label["alert_type"], []).append(index)

    # Build compatible edges once. Positions distinguish identical label objects.
    compatible = [
        [index for index in windows_by_type.get(event["alert_type"], ())
         if labels[index]["start_frame"] <= event["frame_reference"] <= labels[index]["end_frame"]
         and ("detection_class" not in labels[index]
              or labels[index]["detection_class"] == event.get("detection_class"))]
        for event in events
    ]
    event_windows = {}
    window_owners = {}
    for root in range(len(events)):
        pending = deque([root])
        visited_events = {root}
        predecessor = {}
        while pending:
            event_index = pending.popleft()
            for window_index in compatible[event_index]:
                if window_index in predecessor:
                    continue
                predecessor[window_index] = event_index
                owner = window_owners.get(window_index)
                if owner is None:
                    # Walk back to the new alert, reassigning earlier alerts along the path.
                    while window_index is not None:
                        event_index = predecessor[window_index]
                        previous = event_windows.get(event_index)
                        event_windows[event_index] = window_index
                        window_owners[window_index] = event_index
                        window_index = previous
                    pending.clear()
                    break
                if owner not in visited_events:
                    visited_events.add(owner)
                    pending.append(owner)

    matched, unexpected = [], []
    for index, event in enumerate(events):
        if index not in event_windows:
            unexpected.append(event)
            continue
        label = labels[event_windows[index]]
        frame = event["frame_reference"]
        hit = {"alert_type": event["alert_type"], "frame": frame,
               "frames_from_window_start": frame - label["start_frame"]}
        if "detection_class" in event:
            hit["detection_class"] = event["detection_class"]
        matched.append(hit)
    missed = [label for index, label in enumerate(labels) if index not in window_owners]
    return {"matched": matched, "missed": missed, "unexpected": unexpected}


def filter_alert_scope(events, labels, alert_types=None, detection_classes=None):
    """Select alert types and, optionally, exact equipment classes."""
    types, classes = set(alert_types or ()), set(detection_classes or ())

    def in_scope(item):
        return ((not types or item["alert_type"] in types)
                and (not classes or item.get("detection_class") in classes))

    return [event for event in events if in_scope(event)], [label for label in labels if in_scope(label)]


def validate_labels(labels, frame_count=None):
    if not isinstance(labels, list):
        raise ValueError("Expected a list of alert windows")
    for index, label in enumerate(labels, 1):
        if not isinstance(label, dict):
            raise ValueError(f"Label {index} must be an object")
        kind = label.get("alert_type")
        start, end = label.get("start_frame"), label.get("end_frame")
        if (not isinstance(kind, str) or not kind.strip() or type(start) is not int
                or type(end) is not int or not 0 <= start <= end):
            raise ValueError(f"Label {index} needs an alert type and an inclusive frame range")
        if "detection_class" in label:
            detection_class = label["detection_class"]
            if not isinstance(detection_class, str) or not detection_class.strip():
                raise ValueError(f"Label {index} has an invalid detection_class")
        if frame_count is not None and end >= frame_count:
            raise ValueError(f"Label {index} ends beyond the {frame_count}-frame clip")
    return labels


def event_metrics(score):
    def summarize(matched, missed, unexpected):
        return {
            "matched": matched, "missed": missed, "unexpected": unexpected,
            "precision": matched / (matched + unexpected) if matched + unexpected else None,
            "recall": matched / (matched + missed) if matched + missed else None,
            "f1": 2 * matched / (2 * matched + missed + unexpected)
            if matched + missed + unexpected else None,
        }

    counts = [Counter(event["alert_type"] for event in score[key]) for key in ("matched", "missed", "unexpected")]
    kinds = sorted(set().union(*counts))
    return {
        "overall": summarize(*(counter.total() for counter in counts)),
        "by_type": {kind: summarize(*(counter[kind] for counter in counts)) for kind in kinds},
    }


def acceptance_checks(report, *, min_fps=None, min_precision=None, min_recall=None,
                      max_p95_ms=None, max_false_alerts_per_hour=None):
    checks = {}

    def check(name, measured, target, maximum=False):
        if target is None:
            return
        passed = measured is not None and (measured <= target if maximum else measured >= target)
        checks[name] = {"measured": measured, "target": target, "passed": passed}

    check("processing_fps", report["processing_fps"], min_fps)
    check("frame_latency_p95_ms", report["frame_latency_p95_ms"], max_p95_ms, maximum=True)
    evaluation = report.get("evaluation", {})
    metrics = evaluation.get("metrics", {}).get("by_type", {})
    if min_precision is not None or min_recall is not None:
        kinds = evaluation.get("alert_types") or sorted(metrics)
        if not kinds:
            checks["alert_coverage"] = {"measured": 0, "target": 1, "passed": False}
        for kind in kinds:
            result = metrics.get(kind, {})
            check(f"{kind}.precision", result.get("precision"), min_precision)
            check(f"{kind}.recall", result.get("recall"), min_recall)
    if max_false_alerts_per_hour is not None:
        counts = evaluation.get("metrics", {}).get("overall", {})
        unexpected = counts.get("unexpected")
        seconds = report["frames"] / report["source_fps"]
        rate = 3600 * unexpected / seconds if unexpected is not None and seconds > 0 else None
        check("false_alerts_per_hour", rate, max_false_alerts_per_hour, maximum=True)
    if checks:
        checks["ppe_checkpoint_available"] = {"measured": report["ppe_available"], "target": True,
                                              "passed": report["ppe_available"]}
    return {"passed": all(result["passed"] for result in checks.values()), "checks": checks}


def evaluate(video, camera, max_frames, *, warmup=0, pixelated_preview=False, zone=None,
             device=None, person_image_size=None, ppe_image_size=None, ppe_worker_crops=None, hardhat_model=None,
             person_tile_fallback=None, fall_only_crops=None, hardhat_fallback=None,
             hardhat_tile_confidence=None, hardhat_worker_confidence=None):
    from modules.enhanced_detector import Enhanced2A2SDetector

    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened():
            raise OSError(f"Could not open {video}")
        with TemporaryDirectory() as directory:
            log = Path(directory) / "alerts.jsonl"
            detector = Enhanced2A2SDetector(
                capture, camera, alert_path=log, enable_notifications=False, replay=True,
                device=device, person_image_size=person_image_size, ppe_image_size=ppe_image_size,
                ppe_worker_crops=ppe_worker_crops, hardhat_model=hardhat_model,
                person_tile_fallback=person_tile_fallback, fall_only_crops=fall_only_crops,
                hardhat_fallback=hardhat_fallback, hardhat_tile_confidence=hardhat_tile_confidence,
                hardhat_worker_confidence=hardhat_worker_confidence,
            )
            try:
                detector.profile = []
                detector.pixelated_preview = pixelated_preview
                if zone is not None:
                    detector.set_zone({
                        **detector.zone_settings, **validate_zone(zone),
                        "version": zone.get("version", "evaluation"),
                    })
                durations = []
                frames_with_people = 0
                while max_frames is None or detector.frame_count < max_frames:
                    started = perf_counter()
                    ok, frame = capture.read()
                    if not ok:
                        break
                    processed = detector.process_frame(cv2.resize(frame, (detector.frame_width, detector.frame_height)))
                    frames_with_people += detector.stats["current_people_count"] > 0
                    cv2.imencode(".jpg", processed)
                    durations.append(perf_counter() - started)
                    detector.frame_count += 1
                if not detector.frame_count:
                    raise ValueError("Video contains no readable frames")
                measured = durations[warmup:]
                if not measured:
                    raise ValueError("Warm-up must be shorter than the processed clip")
                timings = {}
                for stage in detector.profile[0]:
                    values = sorted(frame[stage] for frame in detector.profile[warmup:])
                    timings[stage] = {"median": round(median(values), 1), "p95": round(values[ceil(.95 * len(values)) - 1], 1)}
                events = [json.loads(line) for line in log.read_text(encoding="utf8").splitlines()] if log.exists() else []
                return {
                    "video": str(video), "camera": camera, "frames": detector.frame_count,
                    "device": detector.device, "person_checkpoint": detector.model_version,
                    "ppe_checkpoint": detector.ppe_detector.model_path,
                    "person_image_size": detector.person_image_size,
                    "person_tile_fallback": detector.person_tile_fallback,
                    "ppe_image_size": detector.ppe_detector.image_size,
                    "ppe_worker_crops": detector.ppe_worker_crops,
                    "fall_only_crops": detector.fall_only_crops,
                    "hardhat_worker_confidence": detector.hardhat_detector.worker_confidence if detector.hardhat_detector else None,
                    "hardhat_tile_confidence": detector.hardhat_detector.tile_confidence if detector.hardhat_detector else None,
                    "hardhat_model": str(detector.hardhat_detector.model_path) if detector.hardhat_detector else None,
                    "hardhat_fallback": str(detector.hardhat_fallback.model_path) if detector.hardhat_fallback else None,
                    "pixelated_preview": pixelated_preview,
                    "ppe_available": detector.ppe_detector.model_available, "zone": detector.zone_settings,
                    "source_fps": detector.fps,
                    "processing_fps": round(len(measured) / sum(measured), 4),
                    "frame_latency_p95_ms": round(sorted(measured)[ceil(.95 * len(measured)) - 1] * 1000, 2),
                    "people_observations": detector.stats["total_detections"],
                    "frames_with_people": frames_with_people,
                    "alerts_by_type": dict(Counter(event["alert_type"] for event in events)),
                    "events": events, "stage_timings_ms": timings, "warmup_frames": warmup,
                }
            finally:
                detector.cleanup()
    finally:
        capture.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--camera", default="cam_01")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--labels", type=Path, help="JSON array of expected alert windows")
    parser.add_argument("--alert-type", action="append",
                        help="Score only this alert type. Repeat to select multiple types.")
    parser.add_argument("--detection-class", action="append",
                        help="Score only this exact detection class. Repeat to select multiple classes.")
    parser.add_argument("--zone", type=Path, help="Zone object exported from /api/zone")
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--cpu-threads", type=int)
    parser.add_argument("--opencv-threads", type=int)
    parser.add_argument("--device", choices=("cpu", "cuda"), help="Override the camera profile's compute device")
    parser.add_argument("--person-tile-fallback", action=argparse.BooleanOptionalAction,
                        help="Retry frames without a person detection in two overlapping tiles")
    parser.add_argument("--person-image-size", type=int, help="Override the person model input size for this run")
    parser.add_argument("--min-fps", type=float, help="Fail below this processing throughput")
    parser.add_argument("--max-p95-ms", type=float, help="Fail above this processing time per frame in milliseconds")
    parser.add_argument("--min-precision", type=float, help="Require at least this precision for each scored alert type")
    parser.add_argument("--min-recall", type=float, help="Require at least this recall for each scored alert type")
    parser.add_argument("--max-false-alerts-per-hour", type=float,
                        help="Fail above this unexpected-alert rate across the selected alert types")
    parser.add_argument("--hardhat-worker-confidence", type=float, help="Threshold for one combined worker crop pass")
    parser.add_argument("--hardhat-tile-confidence", type=float, help="Minimum confidence for extra small-head views")
    parser.add_argument("--hardhat-model", type=Path, help="Local compatible ONNX bare-head model")
    parser.add_argument("--hardhat-fallback", type=Path,
                        help="Second local ONNX model for workers without primary hard-hat evidence")
    parser.add_argument("--fall-only-crops", action=argparse.BooleanOptionalAction,
                        help="Accept only possible-fall evidence from extra worker views")
    parser.add_argument("--ppe-worker-crops", type=int, help="Extra enlarged worker views per frame (0 to 4)")
    parser.add_argument("--ppe-image-size", type=int, help="Override the PPE model input size for this run")
    parser.add_argument("--pixelated-preview", action="store_true")
    args = parser.parse_args()
    if args.warmup < 0 or (args.cpu_threads is not None and args.cpu_threads < 1):
        parser.error("Warm-up must be nonnegative and CPU threads positive")
    if args.opencv_threads is not None:
        if args.opencv_threads < 1:
            parser.error("OpenCV threads must be positive")
        cv2.setNumThreads(args.opencv_threads)
    if args.cpu_threads:
        from modules.inference_threads import configure_cpu_threads
        configure_cpu_threads(args.cpu_threads)
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be positive")
    if (args.alert_type or args.detection_class) and not args.labels:
        parser.error("Alert type and detection class filters require --labels")
    if args.labels and args.max_frames is not None:
        parser.error("Score labels against a complete clip")
    for target in (args.min_fps, args.max_p95_ms):
        if target is not None and (not isfinite(target) or target <= 0):
            parser.error("Performance targets must be finite positive numbers")
    quality_targets = (args.min_precision, args.min_recall)
    false_alert_target = args.max_false_alerts_per_hour
    if (any(target is not None for target in quality_targets) or false_alert_target is not None) and not args.labels:
        parser.error("Alert quality targets require --labels")
    if false_alert_target is not None and (not isfinite(false_alert_target) or false_alert_target < 0):
        parser.error("--max-false-alerts-per-hour must be finite and nonnegative")
    if any(target is not None and not 0 <= target <= 1 for target in quality_targets):
        parser.error("Precision and recall targets must be between 0 and 1")
    try:
        labels = validate_labels(json.loads(args.labels.read_text(encoding="utf8"))) if args.labels else None
        zone = json.loads(args.zone.read_text(encoding="utf8")) if args.zone else None
        if args.zone:
            validate_zone(zone)
        if args.detection_class:
            scoped_labels = filter_alert_scope([], labels, args.alert_type)[1]
            if any("detection_class" not in label for label in scoped_labels):
                raise ValueError("All labels in the selected alert types need detection_class for class-scoped scoring")
        if args.person_image_size is not None:
            validate_image_size(args.person_image_size, "Person model")
        if args.ppe_image_size is not None:
            validate_image_size(args.ppe_image_size)
        if args.ppe_worker_crops is not None:
            validate_crop_limit(args.ppe_worker_crops)
        report = evaluate(args.video, args.camera, args.max_frames, warmup=args.warmup,
                          pixelated_preview=args.pixelated_preview, zone=zone,
                          device=args.device, person_image_size=args.person_image_size,
                          ppe_image_size=args.ppe_image_size, ppe_worker_crops=args.ppe_worker_crops,
                          hardhat_model=args.hardhat_model, person_tile_fallback=args.person_tile_fallback,
                          fall_only_crops=args.fall_only_crops, hardhat_fallback=args.hardhat_fallback,
                          hardhat_tile_confidence=args.hardhat_tile_confidence,
                          hardhat_worker_confidence=args.hardhat_worker_confidence)
        if labels is not None:
            labels = validate_labels(labels, report["frames"])
            events, labels = filter_alert_scope(report["events"], labels, args.alert_type, args.detection_class)
            score = score_alerts(events, labels)
            report["evaluation"] = {**score, "metrics": event_metrics(score), "alert_types": args.alert_type}
            if args.detection_class:
                report["evaluation"]["detection_classes"] = args.detection_class
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    acceptance = acceptance_checks(
        report, min_fps=args.min_fps, max_p95_ms=args.max_p95_ms,
        min_precision=args.min_precision, min_recall=args.min_recall,
        max_false_alerts_per_hour=false_alert_target,
    )
    if acceptance["checks"]:
        report["acceptance"] = acceptance
    print(json.dumps(report, indent=2))
    return 0 if acceptance["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
