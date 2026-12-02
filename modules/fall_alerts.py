"""Suppress repeat fall alerts after a tracking ID changes."""


class RecentFallAlerts:
    def __init__(self, window_seconds=2):
        self.window_seconds = window_seconds
        self.alerts = {}

    def clear(self):
        self.alerts.clear()

    def is_duplicate(self, track_id, people, timestamp):
        self.alerts = {
            key: (time, box)
            for key, (time, box) in self.alerts.items()
            if 0 <= timestamp - time <= self.window_seconds
        }
        box = people[track_id]["bbox"]
        return any(
            old_id != track_id and old_id not in people and overlap(box, old_box) >= 0.4
            for old_id, (_, old_box) in self.alerts.items()
        )

    def record(self, track_id, box, timestamp):
        self.alerts[track_id] = timestamp, tuple(box)


def overlap(first, second):
    x1, y1, x2, y2 = first
    a1, b1, a2, b2 = second
    intersection = max(0, min(x2, a2) - max(x1, a1)) * max(0, min(y2, b2) - max(y1, b1))
    union = (x2 - x1) * (y2 - y1) + (a2 - a1) * (b2 - b1) - intersection
    return intersection / union if union > 0 else 0
