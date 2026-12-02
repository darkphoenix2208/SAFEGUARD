import cv2
import os
import logging
from ultralytics import YOLO

logger = logging.getLogger(__name__)

# FIX #18 — all violation class names from config.yaml, not just hat/vest
VIOLATION_CLASSES = {
    "no-hardhat", "no-safety vest", "no-gloves", "no-goggles", "no-mask",
    # common alternative spellings from various model training sets
    "no hardhat", "no vest", "no_hardhat", "no_vest", "no_gloves", "no_goggles", "no_mask",
}

class PPEDetector:
    """
    Real YOLOv8 PPE detection using pretrained weights.
    Detects all configured violation classes (hard hat, vest, gloves, goggles, mask).
    """
    def __init__(self, confidence_threshold=0.30, model_path=None, alert_classes=None):
        self.confidence_threshold = confidence_threshold
        self.violation_classes = {name.lower() for name in alert_classes} if alert_classes else VIOLATION_CLASSES
        self.model_path = model_path or os.path.join('weights', 'ppe_yolov8.pt')
        try:
            self.model = YOLO(self.model_path)
            self.model_available = True
        except Exception as e:
            logger.error(f"Failed to load PPE model from {self.model_path}: {e}")
            self.model_available = False
            self.model = None
            
    def process_frame(self, frame):
        """
        Run PPE detection on frame.
        Returns (alerts list, annotated frame).
        """
        alerts = []
        if not self.model_available:
            return alerts, frame
            
        try:
            results = self.model(frame, verbose=False)[0]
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
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    cv2.putText(frame, f"{cls_name.upper()} ({conf:.2f})", (x1, y1 - 10),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                else:
                    # Compliant equipment — draw green box
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, cls_name.upper(), (x1, y1 - 10),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                      
        except Exception as e:
            logger.error(f"Error in PPE detection: {e}")
            
        return alerts, frame

