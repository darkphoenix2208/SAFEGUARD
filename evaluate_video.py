"""Run the dashboard detector on a clip and optionally score labeled alerts."""
import argparse
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from statistics import median
from math import ceil

import cv2

from modules.ppe_detector import validate_image_size
from modules.zone_settings import validate_zone


def score_alerts(events, labels):
    """Match each emitted alert to at most one labeled window of the same type."""
    available = sorted(labels, key=lambda label: label["end_frame"])
    matched = []
    unexpected = []
    for event in sorted(events, key=lambda item: item["frame_reference"]):
        frame = event["frame_reference"]
        label = next((window for window in available
                      if window["alert_type"] == event["alert_type"]
                      and window["start_frame"] <= frame <= window["end_frame"]), None)
        if label is None:
            unexpected.append(event)
        else:
            available.remove(label)
            matched.append({"alert_type": event["alert_type"], "frame": frame,
                            "frames_from_window_start": frame - label["start_frame"]})
    return {"matched": matched, "missed": available, "unexpected": unexpected}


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


def evaluate(video, camera, max_frames, *, warmup=0, pixelated_preview=False, zone=None, device=None, ppe_image_size=None):
    from modules.enhanced_detector import Enhanced2A2SDetector

    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened():
            raise OSError(f"Could not open {video}")
        with TemporaryDirectory() as directory:
            log = Path(directory) / "alerts.jsonl"
            detector = Enhanced2A2SDetector(
                capture, camera, alert_path=log, enable_notifications=False, replay=True,
                device=device, ppe_image_size=ppe_image_size,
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
                while max_frames is None or detector.frame_count < max_frames:
                    started = perf_counter()
                    ok, frame = capture.read()
                    if not ok:
                        break
                    processed = detector.process_frame(cv2.resize(frame, (detector.frame_width, detector.frame_height)))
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
                    "ppe_image_size": detector.ppe_detector.image_size,
                    "pixelated_preview": pixelated_preview,
                    "ppe_available": detector.ppe_detector.model_available, "zone": detector.zone_settings,
                    "source_fps": detector.fps, "processing_fps": round(len(measured) / sum(measured), 2),
                    "people_observations": detector.stats["total_detections"],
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
    parser.add_argument("--zone", type=Path, help="Zone object exported from /api/zone")
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--cpu-threads", type=int)
    parser.add_argument("--opencv-threads", type=int)
    parser.add_argument("--device", choices=("cpu", "cuda"), help="Override the camera profile's compute device")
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
        import torch
        torch.set_num_threads(args.cpu_threads)
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be positive")
    if args.alert_type and not args.labels:
        parser.error("--alert-type requires --labels")
    if args.labels and args.max_frames is not None:
        parser.error("Score labels against a complete clip")
    try:
        labels = validate_labels(json.loads(args.labels.read_text(encoding="utf8"))) if args.labels else None
        zone = json.loads(args.zone.read_text(encoding="utf8")) if args.zone else None
        if args.zone:
            validate_zone(zone)
        if args.ppe_image_size is not None:
            validate_image_size(args.ppe_image_size)
        report = evaluate(args.video, args.camera, args.max_frames, warmup=args.warmup,
                          pixelated_preview=args.pixelated_preview, zone=zone,
                          device=args.device, ppe_image_size=args.ppe_image_size)
        if labels is not None:
            labels = validate_labels(labels, report["frames"])
            events = report["events"]
            if args.alert_type:
                scope = set(args.alert_type)
                events = [event for event in events if event["alert_type"] in scope]
                labels = [label for label in labels if label["alert_type"] in scope]
            score = score_alerts(events, labels)
            report["evaluation"] = {**score, "metrics": event_metrics(score), "alert_types": args.alert_type}
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
