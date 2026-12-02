"""Score bare-head boxes in a local FiftyOne detection manifest against a hard-hat ONNX model."""
import argparse
import json
from pathlib import Path

import cv2

from modules.hardhat_detector import HardhatDetector, box_iou


def evaluate_images(rows, media_dir, detector, detect_people=None):
    matched = extra = missed = false_images = image_count = negative_images = 0
    for row in rows:
        image = cv2.imread(str(media_dir / Path(row["filepath"]).name))
        if image is None:
            raise OSError(f"Cannot decode {row['filepath']}")
        height, width = image.shape[:2]
        targets = []
        for obj in row["ground_truth"]["detections"]:
            if obj["label"] == "head":
                x, y, w, h = obj["bounding_box"]
                targets.append([x * width, y * height, (x + w) * width, (y + h) * height])
        predictions = detector.detect(image, detect_people(image)) if detect_people else detector.detect(image)
        events = sorted(predictions, key=lambda item: -item["confidence"])
        negative_images += not targets
        false_images += bool(events and not targets)
        image_count += 1
        for event in events:
            box = event["bbox"]
            best = max(targets, key=lambda target: box_iou(box, target), default=None)
            if best is not None and box_iou(box, best) >= 0.5:
                targets.remove(best)
                matched += 1
            else:
                extra += 1
        missed += len(targets)
    if not image_count:
        raise ValueError("Empty image manifest")
    return {"images": image_count, "matched_heads": matched, "extra_boxes": extra,
            "missed_heads": missed, "negative_images": negative_images,
            "negative_images_flagged": false_images}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="JSON list of annotated image records")
    parser.add_argument("model", type=Path)
    parser.add_argument("--media-dir", type=Path, help="Directory containing image basenames")
    parser.add_argument("--confidence", type=float, default=0.30)
    parser.add_argument("--hardhat-tile-confidence", type=float)
    parser.add_argument("--hardhat-worker-confidence", type=float)
    parser.add_argument("--person-model", type=Path, help="Local YOLO person checkpoint for worker crops")
    args = parser.parse_args()
    if not 0 < args.confidence <= 1:
        parser.error("Confidence must be greater than zero and at most one")
    detect_people = None
    if args.hardhat_worker_confidence is not None:
        if args.person_model is None or not args.person_model.is_file():
            parser.error("Worker crops require an existing local --person-model")
        from ultralytics import YOLO

        person_model = YOLO(str(args.person_model))

        def detect_people(image):
            result = person_model.predict(image, imgsz=512, conf=0.30, classes=[0], device="cpu", verbose=False)
            return result[0].boxes.xyxy.cpu().tolist()

    detector = HardhatDetector(args.model, args.confidence, tile_confidence=args.hardhat_tile_confidence,
                               worker_confidence=args.hardhat_worker_confidence)
    rows = json.loads(args.manifest.read_text(encoding="utf8"))
    print(json.dumps(evaluate_images(rows, args.media_dir or args.manifest.parent, detector, detect_people), indent=2))


if __name__ == "__main__":
    main()
