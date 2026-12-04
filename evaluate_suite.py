"""Evaluate named video samples with Safeguard's normal detector and alert rules."""
import argparse
import hashlib
import platform
from collections import Counter
import json
import sys
from pathlib import Path

import cv2

from evaluate_video import evaluate, event_metrics, filter_alert_scope, score_alerts, validate_labels


def score_case(case, report):
    """Keep every alert in the report and score only the annotated classes."""
    labels = validate_labels(case.get("labels", []), report["frames"])
    scope = case.get("alert_types")
    classes = case.get("detection_classes")
    if not isinstance(scope, list) or not scope or any(not isinstance(kind, str) or not kind for kind in scope):
        raise ValueError("Each replay case must declare its annotated alert_types")
    if classes is not None and (not isinstance(classes, list) or not classes
                                or any(not isinstance(kind, str) or not kind for kind in classes)):
        raise ValueError("detection_classes must be a nonempty list of class names")
    events, selected_labels = filter_alert_scope(report["events"], labels, scope, classes)
    if selected_labels != labels:
        raise ValueError("A label falls outside the declared annotation scope")
    if case.get("distinct_tracks"):
        # Repeated cooldown notifications by the same track count as extra alerts.
        # They cannot satisfy a second worker's expected event.
        seen = set()
        unique = []
        duplicates = []
        for event in sorted(events, key=lambda item: item["frame_reference"]):
            worker = (event["alert_type"], event.get("detection_class"), event.get("person_id"))
            if worker[2] is None or worker in seen:
                duplicates.append(event)
            else:
                seen.add(worker)
                unique.append(event)
        score = score_alerts(unique, labels)
        score["unexpected"].extend(duplicates)
    else:
        score = score_alerts(events, labels)
    frames_with_people = report["frames_with_people"]
    min_people_frames = case.get("min_frames_with_people", 1)
    if type(min_people_frames) is not int or not 0 <= min_people_frames <= report["frames"]:
        raise ValueError("min_frames_with_people must be an integer within the replay length")
    return {
        "passed": not score["missed"] and not score["unexpected"] and frames_with_people >= min_people_frames,
        "frames": report["frames"], "frames_with_people": frames_with_people,
        "min_frames_with_people": min_people_frames,
        "source_fps": report.get("source_fps"),
        "frame_latency_p95_ms": report.get("frame_latency_p95_ms"),
        "processing_fps": report["processing_fps"], "alerts_by_type": dict(Counter(
            event["alert_type"] for event in report["events"]
        )),
        "events": report["events"], "scored_alert_types": scope, "scored_detection_classes": classes,
        **score, "metrics": event_metrics(score),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--media-dir", type=Path, help="Base directory for the local clips")
    parser.add_argument("--hardhat-worker-confidence", type=float, help="Threshold for one combined worker crop pass")
    parser.add_argument("--hardhat-tile-confidence", type=float, help="Minimum confidence for extra small-head views")
    parser.add_argument("--hardhat-model", type=Path)
    parser.add_argument("--hardhat-fallback", type=Path)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--min-fps", type=float, help="Require this processing FPS on every individual clip")
    parser.add_argument("--person-image-size", type=int, default=512)
    parser.add_argument("--ppe-image-size", type=int, default=416)
    args = parser.parse_args()
    if args.cpu_threads < 1:
        parser.error("--cpu-threads must be positive")
    if args.min_fps is not None and not 0 < args.min_fps < float("inf"):
        parser.error("--min-fps must be positive and finite")
    from modules.inference_threads import configure_cpu_threads

    configure_cpu_threads(args.cpu_threads)
    cv2.setNumThreads(args.cpu_threads)
    try:
        manifest = args.manifest.read_bytes()
        cases = json.loads(manifest)
        if not isinstance(cases, list) or not cases:
            raise ValueError("Expected a nonempty list of replay cases")
        media_dir = args.media_dir or args.manifest.parent
        profiles = {
            "hardhat": {"hardhat_model": args.hardhat_model, "hardhat_fallback": args.hardhat_fallback,
                        "hardhat_tile_confidence": args.hardhat_tile_confidence,
                        "hardhat_worker_confidence": args.hardhat_worker_confidence},
            "fall": {"ppe_worker_crops": 1, "fall_only_crops": True},
            "zone": {},
        }
        results = []
        for case in cases:
            profile = case["profile"]
            if profile == "hardhat" and args.hardhat_model is None:
                raise ValueError("Hard-hat cases require --hardhat-model")
            report = evaluate(
                media_dir / case["video"], case.get("camera", "cam_01"), None,
                device="cpu", pixelated_preview=True, person_image_size=args.person_image_size,
                ppe_image_size=args.ppe_image_size,
                zone=case.get("zone"), **profiles[profile],
            )
            result = {"name": case["name"], "profile": profile, **score_case(case, report)}
            if args.min_fps is not None:
                result["min_fps"] = args.min_fps
                result["throughput_passed"] = report["processing_fps"] >= args.min_fps
                result["passed"] = result["passed"] and result["throughput_passed"]
            results.append(result)
            print(f"{'PASS' if result['passed'] else 'FAIL'} {case['name']}", file=sys.stderr, flush=True)
    except (KeyError, OSError, TypeError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    passed = all(result["passed"] for result in results)
    print(json.dumps({
        "passed": passed,
        "manifest_sha256": hashlib.sha256(manifest).hexdigest(),
        "environment": {
            "system": platform.platform(), "processor": platform.processor(),
            "device": "cpu", "cpu_threads": args.cpu_threads, "opencv": cv2.__version__,
        },
        "configuration": {
            "person_image_size": args.person_image_size, "ppe_image_size": args.ppe_image_size,
            "worker_confidence": args.hardhat_worker_confidence,
            "tile_confidence": args.hardhat_tile_confidence,
        },
        "cases": results,
    }, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
