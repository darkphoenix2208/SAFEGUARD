"""Validate and save the editable polygon for a single camera."""
import json
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

from .config_loader import get_config


def _edges_intersect(a, b, c, d):
    def orientation(start, end, point):
        return ((end[0] - start[0]) * (point[1] - start[1])
                - (end[1] - start[1]) * (point[0] - start[0]))

    for axis in (0, 1):
        left = max(min(a[axis], b[axis]), min(c[axis], d[axis]))
        right = min(max(a[axis], b[axis]), max(c[axis], d[axis]))
        if left > right:
            return False
    return (orientation(a, b, c) * orientation(a, b, d) <= 0
            and orientation(c, d, a) * orientation(c, d, b) <= 0)


def validate_zone(data):
    if not isinstance(data, dict):
        raise ValueError("Expected a zone object")
    name, seconds, points = (data.get(key) for key in ("name", "dwell_threshold_sec", "danger_zone_norm"))
    if not isinstance(name, str) or not 1 <= len(name.strip()) <= 60:
        raise ValueError("Enter a zone name between 1 and 60 characters")
    if type(seconds) not in (int, float) or not 0.1 <= seconds <= 300:
        raise ValueError("Set dwell between 0.1 and 300 seconds")
    if not isinstance(points, list) or not 3 <= len(points) <= 16 or any(
        not isinstance(point, list) or len(point) != 2 or any(type(n) not in (float, int) or not 0 <= n <= 1 for n in point)
        for point in points
    ):
        raise ValueError("Draw a polygon with 3 to 16 points")
    if len({tuple(point) for point in points}) != len(points) or cv2.contourArea(np.float32(points)) < .001:
        raise ValueError("Draw a boundary enclosing a visible area with distinct points")
    for i, a in enumerate(points):
        b = points[(i + 1) % len(points)]
        for j in range(i + 2, len(points)):
            if i == 0 and j == len(points) - 1:
                continue
            c, d = points[j], points[(j + 1) % len(points)]
            if _edges_intersect(a, b, c, d):
                raise ValueError("Nonadjacent polygon edges cannot touch or cross")
    return {"name": name.strip(), "dwell_threshold_sec": seconds, "danger_zone_norm": points}


def load_zone(path, camera):
    zone = {"name": "Danger zone", "version": "default", **get_config(camera)["zone_intrusion"]}
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf8"))
        if camera in saved:
            zone.update(validate_zone(saved[camera]), version=saved[camera]["version"])
    return zone


def save_zone(path, camera, data):
    saved = json.loads(path.read_text(encoding="utf8")) if path.exists() else {}
    saved[camera] = {**validate_zone(data), "version": uuid4().hex}
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(saved, indent=2), encoding="utf8")
    temporary.replace(path)
    return load_zone(path, camera)
