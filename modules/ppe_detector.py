from .inference_threads import preserve_cpu_threads

import cv2
import os
import logging

logger = logging.getLogger(__name__)

# FIX #18 — all violation class names from config.yaml, not just hat/vest
VIOLATION_CLASSES = {
    "no-hardhat", "no-safety vest", "no-gloves", "no-goggles", "no-mask",
    # common alternative spellings from various model training sets
    "no hardhat", "no vest", "no_hardhat", "no_vest", "no_gloves", "no_goggles", "no_mask",
}

def validate_image_size(size, model="PPE"):
    if type(size) is not int or not 320 <= size <= 1280 or size % 32:
        raise ValueError(f"{model} image size must be a multiple of 32 between 320 and 1280")
    return size


def validate_crop_limit(limit):
    if type(limit) is not int or not 0 <= limit <= 4:
        raise ValueError("Worker crop limit must be an integer from 0 to 4")
    return limit


def associate_evidence(events, people):
    """Return the strongest evidence for each unambiguous person and class."""
    associated = {}
    for event in events:
        x1, y1, x2, y2 = event["bbox"]
        area = (x2 - x1) * (y2 - y1)
        if x2 <= x1 or y2 <= y1:
            continue

        overlaps = []
        for track, person in people.items():
            left, top, right, bottom = person["bbox"]
            width = max(0, min(x2, right) - max(x1, left))
            height = max(0, min(y2, bottom) - max(y1, top))
            if width and height:
                overlaps.append((width * height / area, track))
        if not overlaps:
            continue
        overlaps.sort(key=lambda match: match[0], reverse=True)
        coverage, track = overlaps[0]
        if coverage < 0.5 or (len(overlaps) > 1 and coverage - overlaps[1][0] < 0.15):
            continue
        key = (track, event["class"])
        if key not in associated or event["confidence"] > associated[key]["confidence"]:
            associated[key] = event
    return associated


def add_hardhat_fallback(evidence, people, frame, fallback):
    """Use fallback evidence for visible tracks without a missing-hard-hat detection."""
    missing_tracks = {track for track in people if (track, "no-hardhat") not in evidence}
    if not missing_tracks:
        return

    # Associate against all workers so an overlapping worker cannot inherit another alert.
    for key, event in associate_evidence(fallback.detect(frame), people).items():
        if key[0] in missing_tracks:
            evidence[key] = {**event, "view": "hardhat_fallback"}


def confirm_hardhat_evidence(history, frame_number, observed_keys, required):
    """Keep one missed frame within a window of explicit bare-head observations."""
    cutoff = frame_number - required
    recent = {}
    for key, frames in history.items():
        kept = [frame for frame in frames if frame >= cutoff]
        if kept:
            recent[key] = kept
    for key in observed_keys:
        frames = recent.setdefault(key, [])
        if not frames or frames[-1] != frame_number:
            frames.append(frame_number)
    return recent


class PPEDetector:
    """
    Real YOLOv8 PPE detection using pretrained weights.
    Detects all configured violation classes (hard hat, vest, gloves, goggles, mask).
    """
    def __init__(self, confidence_threshold=0.30, model_path=None, alert_classes=None, device=None, *, image_size=640):
        self.confidence_threshold = confidence_threshold
        self.image_size = validate_image_size(image_size)
        self.violation_classes = {name.lower() for name in alert_classes} if alert_classes else VIOLATION_CLASSES
        self.model_path = model_path or os.path.join('weights', 'ppe_yolov8.pt')
        try:
            from ultralytics import YOLO

            self.model = YOLO(self.model_path)
            preserve_cpu_threads(self.model)
            if device is not None:
                self.model.to(device)
            model_names = self.model.names
            names = {name.lower() for name in (model_names.values() if isinstance(model_names, dict) else model_names)}
            missing = self.violation_classes - names if alert_classes else set()
            if missing:
                raise ValueError(f"Configured PPE classes absent from checkpoint: {', '.join(sorted(missing))}")
            self.model_available = True
        except Exception as e:
            logger.error(f"Failed to load PPE model from {self.model_path}: {e}")
            self.model_available = False
            self.model = None
            
    def detect_worker_crops(self, frame, boxes, *, fall_only=False):
        """Enlarge workers before inference and map evidence back to frame coordinates."""
        events = []
        frame_height, frame_width = frame.shape[:2]
        for x1, y1, x2, y2 in boxes:
            width, height = x2 - x1, y2 - y1
            if min(width, height) < 16:
                continue
            padding_x, padding_y = round(width * 0.12), round(height * 0.10)
            left, top = max(0, x1 - padding_x), max(0, y1 - padding_y)
            right, bottom = min(frame_width, x2 + padding_x), min(frame_height, y2 + padding_y)
            if right <= left or bottom <= top:
                continue
            crop_events, _ = self.process_frame(frame[top:bottom, left:right], annotate=False, raise_on_error=True)
            for event in crop_events:
                if fall_only and event["type"] != "possible_fall":
                    continue
                a, b, c, d = event["bbox"]
                events.append({**event, "bbox": [a + left, b + top, c + left, d + top], "view": "worker_crop"})
        return events

    def process_frame(self, frame, *, annotate=True, raise_on_error=False):
        """
        Run PPE detection on frame.
        Returns (alerts list, annotated frame).
        """
        alerts = []
        if not self.model_available:
            return alerts, frame
            
        try:
            results = self.model(frame, imgsz=self.image_size, verbose=False)[0]
            for box in results.boxes:
                conf = float(box.conf[0])
                if conf < self.confidence_threshold:
                    continue
                    
                cls_id = int(box.cls[0])
                cls_name = self.model.names[cls_id]
                cls_lower = cls_name.lower()
                
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0]]

                # FIX #18 — check against full VIOLATION_CLASSES set, not just hat/vest
                if cls_lower == 'fall-detected':
                    alerts.append({'type': 'possible_fall', 'class': cls_lower, 'message': 'Possible fall detected', 'bbox': [x1,y1,x2,y2], 'confidence': conf})
                elif cls_lower in self.violation_classes:
                    alerts.append({
                        'type': 'ppe_violation',
                        'class': cls_lower,
                        'message': f'PPE violation: {cls_name}',
                        'bbox': [float(x1), float(y1), float(x2), float(y2)],
                        'confidence': conf
                    })
                    if annotate:
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                        cv2.putText(frame, f"{cls_name.upper()} ({conf:.2f})", (x1, y1 - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                elif annotate:
                    # Compliant equipment — draw green box
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, cls_name.upper(), (x1, y1 - 10),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                      
        except Exception as e:
            if raise_on_error:
                raise RuntimeError("PPE inference failed") from e
            logger.exception("PPE inference failed")
            
        return alerts, frame

