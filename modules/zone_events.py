"""Measure zone dwell from observed frames and tolerate short track occlusions."""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Occupancy:
    last_seen: float
    dwell: float = 0
    frames: int = 0
    missing: bool = False


class ZoneDwell:
    def __init__(self, config):
        self.polygon = np.asarray(config["danger_zone_norm"], dtype=np.float32)
        self.seconds = config["dwell_threshold_sec"]
        self.frames = config["min_consec_frames"]
        self.occlusion_grace = config.get("occlusion_grace_sec", 0)
        self.history = {}

    def update(self, observations, width, height, video_time):
        polygon = self.polygon * np.array([width, height], dtype=np.float32)
        current = {}
        events = {}
        for track, previous in self.history.items():
            if track not in observations and self.occlusion_grace > 0:
                if 0 <= video_time - previous.last_seen <= self.occlusion_grace:
                    previous.missing = True
                    current[track] = previous
        for track, centroid in observations.items():
            if cv2.pointPolygonTest(polygon, tuple(map(float, centroid)), False) < 0:
                continue
            previous = self.history.get(track)
            state = Occupancy(video_time, frames=1)
            if previous is not None:
                elapsed = video_time - previous.last_seen
                if elapsed >= 0 and (not previous.missing or elapsed <= self.occlusion_grace):
                    state.frames += previous.frames
                    # Count the visible segments only. A missing track cannot trigger an alert.
                    state.dwell = previous.dwell + (0 if previous.missing else elapsed)
            current[track] = state
            events[track] = (state.dwell, state.frames, state.dwell >= self.seconds and state.frames >= self.frames)
        self.history = current
        return events
