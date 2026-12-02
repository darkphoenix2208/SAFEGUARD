"""Persist short, redacted zone replays and operator reviews."""
import base64
from collections import deque
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from threading import RLock
import time
from uuid import uuid4

import cv2
import numpy as np


class IncidentStore:
    def __init__(self, path, retention_days=7, limit=100):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.retention = retention_days * 86400
        self.limit = limit
        self._lock = RLock()
        self._recent = deque(maxlen=40)
        self._pending = {}
        with closing(self._connect()) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS incidents (
                id TEXT PRIMARY KEY, created REAL NOT NULL, metadata TEXT NOT NULL,
                frames TEXT NOT NULL, verdict TEXT, note TEXT
            )""")
            self._prune(db)

    def _connect(self):
        db = sqlite3.connect(self.path)
        db.execute("PRAGMA secure_delete = ON")
        return db

    def _prune(self, db):
        db.execute("DELETE FROM incidents WHERE created < ?", (time.time() - self.retention,))
        db.execute("""DELETE FROM incidents WHERE id IN
            (SELECT id FROM incidents ORDER BY created DESC LIMIT -1 OFFSET ?)""", (self.limit,))

    def append(self, timestamp, image, polygon, tracks, alerts):
        # Remove fine detail across the entire image, independent of face detection.
        with self._lock:
            if not alerts and self._recent and timestamp - self._recent[-1]["time"] < 0.2:
                return
            reduced = cv2.resize(image, (80, 45), interpolation=cv2.INTER_AREA)
            redacted = cv2.resize(reduced, (640, 360), interpolation=cv2.INTER_NEAREST)
            points = np.rint(np.asarray(polygon) * [640, 360]).astype(np.int32)
            cv2.polylines(redacted, [points], True, (65, 220, 255), 2)
            hit_ids = {str(a["person_id"]) for a in alerts}
            for item in self._pending.values():
                hit_ids.add(str(item["event"]["person_id"]))
            for key, info in tracks.items():
                x1, y1, x2, y2 = (int(v / 2) for v in info["bbox"])
                color = (65, 220, 255) if key in hit_ids else (180, 180, 180)
                cv2.rectangle(redacted, (x1, y1), (x2, y2), color, 2)
                cv2.putText(redacted, key, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, .5, color, 1)
            ok, encoded = cv2.imencode(".jpg", redacted, [cv2.IMWRITE_JPEG_QUALITY, 72])
            if not ok:
                return
            sample = {"time": timestamp, "image": base64.b64encode(encoded).decode("ascii")}
            for key, pending in list(self._pending.items()):
                pending["samples"].append(sample)
                if timestamp >= pending["end"] or len(pending["samples"]) >= 50:
                    self._save(key, pending)
                    del self._pending[key]
            for event in alerts:
                key = event.get("incident_id") or uuid4().hex
                snapshot = {"event": event, "trigger": timestamp, "end": timestamp + 3,
                            "samples": [item for item in self._recent if timestamp - item["time"] <= 5] + [sample]}
                self._pending[key] = snapshot
                self._save(key, snapshot)
                if len(self._pending) > 20:
                    del self._pending[next(iter(self._pending))]
            self._recent.append(sample)

    def _save(self, key, pending):
        frames = [{"offset": round(item["time"] - pending["trigger"], 3), "image": item["image"]}
                  for item in pending["samples"]]
        with closing(self._connect()) as db, db:
            db.execute("""INSERT INTO incidents (id, created, metadata, frames) VALUES (?, ?, ?, ?)
                          ON CONFLICT(id) DO UPDATE SET frames = excluded.frames""",
                       (key, time.time(), json.dumps(pending["event"]), json.dumps(frames)))
            self._prune(db)

    def end_capture(self):
        with self._lock:
            # Always discard the buffer before a new capture segment can begin.
            pending_incidents = self._pending
            self._pending = {}
            self._recent.clear()
            for key, pending in pending_incidents.items():
                self._save(key, pending)

    def list(self):
        with closing(self._connect()) as db, db:
            self._prune(db)
            return [{"id": key, **json.loads(meta), "verdict": verdict, "note": note}
                    for key, meta, verdict, note in db.execute(
                        "SELECT id, metadata, verdict, note FROM incidents ORDER BY created DESC")]

    def frames(self, key):
        with closing(self._connect()) as db, db:
            self._prune(db)
            row = db.execute("SELECT frames FROM incidents WHERE id = ?", (key,)).fetchone()
            return json.loads(row[0]) if row else None

    def review(self, key, verdict, note):
        with closing(self._connect()) as db, db:
            self._prune(db)
            return bool(db.execute("UPDATE incidents SET verdict = ?, note = ? WHERE id = ?",
                                   (verdict, note, key)).rowcount)

    def delete(self, key):
        with self._lock, closing(self._connect()) as db, db:
            self._pending.pop(key, None)
            return bool(db.execute("DELETE FROM incidents WHERE id = ?", (key,)).rowcount)
