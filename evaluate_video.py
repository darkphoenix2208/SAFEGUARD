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

from modules.enhanced_detector import Enhanced2A2SDetector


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


def evaluate(video, camera, max_frames, *, warmup=0, pixelated_preview=False):
    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened():
            raise OSError(f"Could not open {video}")
        with TemporaryDirectory() as directory:
            log = Path(directory) / "alerts.jsonl"
            detector = Enhanced2A2SDetector(capture, camera, alert_path=log, enable_notifications=False, replay=True)
            detector.profile = []
            detector.pixelated_preview = pixelated_preview
            durations = []
            try:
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
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--cpu-threads", type=int)
    parser.add_argument("--opencv-threads", type=int)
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
    if args.labels and args.max_frames is not None:
        parser.error("Score labels against a complete clip")
    report = evaluate(args.video, args.camera, args.max_frames, warmup=args.warmup, pixelated_preview=args.pixelated_preview)
    if args.labels:
        labels = json.loads(args.labels.read_text(encoding="utf8"))
        report["evaluation"] = score_alerts(report["events"], labels)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
