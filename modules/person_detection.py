"""Recover small person detections from overlapping camera views."""
import cv2


def detect_people_in_tiles(frame, model, image_size, person_class, confidence):
    """Retry a quiet frame with two overlapping, higher-detail views."""
    width = frame.shape[1]
    tile_width = (width * 3 + 4) // 5  # round each 60%-width view up to a whole pixel
    boxes, scores = [], []
    for left in (0, width - tile_width):
        tile = frame[:, left:left + tile_width]
        results = model(
            tile, imgsz=image_size, classes=[person_class],
            conf=confidence, verbose=False,
        )[0]
        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            if x2 > x1 and y2 > y1:
                boxes.append([left + x1, y1, x2 - x1, y2 - y1])
                scores.append(float(box.conf.item()))
    selected = cv2.dnn.NMSBoxes(boxes, scores, 0, 0.45) if boxes else ()
    people = []
    for index in selected:
        x, y, w, h = boxes[index]
        people.append([x, y, x + w, y + h])
    return people
