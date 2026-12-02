"""Read explicit bare-head detections from a local YOLO ONNX export."""
from ast import literal_eval
from pathlib import Path

import cv2
import numpy as np


class HardhatDetector:
    def __init__(self, model_path, confidence_threshold, *, tile_confidence=None):
        if tile_confidence is not None and (
            type(tile_confidence) not in (int, float) or not confidence_threshold <= tile_confidence <= 1
        ):
            raise ValueError("hardhat_tile_confidence must be between the PPE threshold and 1")
        self.tile_confidence = tile_confidence
        path = Path(model_path)
        if path.suffix.lower() != ".onnx" or not path.is_file():
            raise ValueError("Hard-hat model must be a local .onnx file")
        try:
            import onnxruntime as ort
        except ImportError as error:
            raise RuntimeError("Install onnxruntime to use the hard-hat model") from error

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        inputs = self.session.get_inputs()
        if len(inputs) != 1 or inputs[0].shape != [1, 3, 640, 640] or inputs[0].type != "tensor(float)":
            raise ValueError("Hard-hat model needs a fixed float32 RGB input shaped [1, 3, 640, 640]")
        self.input_name = inputs[0].name
        self.missing_class = self._missing_class(self.session.get_modelmeta().custom_metadata_map)
        output = self.session.get_outputs()
        if len(output) != 1 or output[0].shape != [1, 4 + self.class_count, 8400]:
            raise ValueError("Hard-hat model needs raw YOLO boxes and class scores without embedded NMS")
        self.confidence_threshold = confidence_threshold
        self.model_path = path

    def _missing_class(self, metadata):
        try:
            names = literal_eval(metadata["names"])
            if not isinstance(names, dict) or set(names) != set(range(len(names))):
                raise ValueError
            matches = [key for key, value in names.items() if value.lower() == "no-hardhat"]
            if len(matches) != 1:
                raise ValueError
        except (KeyError, SyntaxError, TypeError, ValueError, AttributeError) as error:
            raise ValueError("Hard-hat model must declare one explicit NO-Hardhat class") from error
        self.class_count = len(names)
        return matches[0]

    def detect(self, frame):
        events = self._detect_view(frame)
        if self.tile_confidence is None:
            return events
        return small_head_tiles(frame, events, self._detect_view, self.tile_confidence)

    def _detect_view(self, frame):
        blob = cv2.dnn.blobFromImage(frame, 1 / 255, (640, 640), swapRB=True)
        predictions = self.session.run(None, {self.input_name: blob})[0][0]
        return bare_head_evidence(predictions, self.missing_class, self.confidence_threshold, frame.shape)


def small_head_tiles(frame, full_frame_events, infer, confidence):
    """Supplement full-frame evidence with small heads from four overlapping crops."""
    height, width = frame.shape[:2]
    tile_h, tile_w = round(height * 0.6), round(width * 0.6)
    candidates = []
    for left in (0, width - tile_w):
        for top in (0, height - tile_h):
            crop = frame[top:top + tile_h, left:left + tile_w]
            for event in infer(crop):
                x, y, right, bottom = event["bbox"]
                if event["confidence"] < confidence or bottom - y > height * 0.20:
                    continue
                if min(x, y, tile_w - right, tile_h - bottom) <= 1:
                    continue
                candidates.append({**event, "bbox": [left + x, top + y, left + right, top + bottom],
                                   "view": "hardhat_tile"})
    events = list(full_frame_events)
    for event in sorted(candidates, key=lambda item: -item["confidence"]):
        if all(box_iou(event["bbox"], other["bbox"]) < 0.45 for other in events):
            events.append(event)
    return events


def box_iou(a, b):
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, right - left) * max(0, bottom - top)
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])
    union = area - intersection
    return intersection / union if union > 0 else 0.0


def bare_head_evidence(predictions, missing_class, threshold, frame_shape):
    height, width = frame_shape[:2]
    scores = predictions[4:]
    candidates = np.flatnonzero((scores.argmax(axis=0) == missing_class) & (scores[missing_class] >= threshold))
    boxes, confidences = [], []
    for index in candidates:
        x, y, w, h = predictions[:4, index]
        if not np.isfinite([x, y, w, h, scores[missing_class, index]]).all():
            continue
        left, right = np.clip([(x - w / 2) * width / 640, (x + w / 2) * width / 640], 0, width)
        top, bottom = np.clip([(y - h / 2) * height / 640, (y + h / 2) * height / 640], 0, height)
        if right > left and bottom > top:
            boxes.append([float(left), float(top), float(right - left), float(bottom - top)])
            confidences.append(float(scores[missing_class, index]))
    if not boxes:
        return []
    selected = cv2.dnn.NMSBoxes(boxes, confidences, max(0, threshold - 1e-6), 0.5)
    events = []
    for index in selected:
        x, y, width, height = boxes[index]
        events.append({
            "class": "no-hardhat", "type": "ppe_violation", "message": "PPE violation: NO-Hardhat",
            "bbox": [x, y, x + width, y + height], "confidence": confidences[index], "view": "hardhat_model",
        })
    return events
