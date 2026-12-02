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

