"""Read recorded footage or reopen a live source after a failed read."""
from pathlib import Path
from threading import Condition, Event, Thread
import time

import cv2


class VideoSource:
    def __init__(self, source, open_capture=cv2.VideoCapture):
        self.target = int(source) if source.isdecimal() else source
        self.recorded = isinstance(self.target, str) and Path(self.target).is_file()
        self._open_capture = open_capture
        self.capture = None

    def open(self):
        self.release()
        if isinstance(self.target, str) and self.target.startswith(("rtsp://", "rtsps://", "http://", "https://")):
            self.capture = self._open_capture(self.target, cv2.CAP_FFMPEG, [
                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 3000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 3000,
            ])
        else:
            self.capture = self._open_capture(self.target)
        return self.capture.isOpened()

    def get(self, prop):
        return self.capture.get(prop) if self.capture is not None else 0

    def read(self):
        if self.capture is None and not self.open():
            self.release()
            return False, None
        ok, frame = self.capture.read()
        if ok:
            return ok, frame
        if self.recorded and self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0):
            return False, None
        self.release()
        return False, None

    def release(self):
        if self.capture is not None:
            self.capture.release()
            self.capture = None

class LatestVideoSource(VideoSource):
    """Acquire live frames independently and retain only the latest unread frame."""

    def __init__(self, source, open_capture=cv2.VideoCapture):
        super().__init__(source, open_capture)
        self._ready = Condition()
        self._stop = Event()
        self._worker = None
        self._latest = None
        self._failed = False
        self.dropped_frames = 0
        self.last_capture_time = None

    def start(self):
        if self._worker and self._worker.is_alive():
            raise RuntimeError("Capture worker is still stopping")
        self._stop.clear()
        with self._ready:
            self._latest = None
            self._failed = False
            self.last_capture_time = None
        self._worker = Thread(target=self._acquire, daemon=True, name="safeguard-capture")
        self._worker.start()

    def _acquire(self):
        delay = .25
        try:
            while not self._stop.is_set():
                try:
                    ok, frame = super().read()
                except (OSError, cv2.error):
                    ok, frame = False, None
                    super().release()
                with self._ready:
                    if ok:
                        if self._latest is not None:
                            self.dropped_frames += 1
                        self._latest = (frame, time.monotonic())
                    else:
                        self._latest = None
                        self._failed = True
                    self._ready.notify_all()
                if ok:
                    delay = .25
                else:
                    self._stop.wait(delay)
                    delay = min(delay * 2, 4)
        finally:
            super().release()

    def read(self):
        with self._ready:
            self._ready.wait_for(lambda: self._latest is not None or self._failed or self._stop.is_set(), 1)
            if self._failed:
                self._failed = False
                return False, None
            if self._latest is None or self._stop.is_set():
                return False, None
            frame, self.last_capture_time = self._latest
            self._latest = None
            return True, frame

    def stop(self):
        self._stop.set()
        with self._ready:
            self._ready.notify_all()
        if self._worker:
            self._worker.join(3.5)
            if self._worker.is_alive():
                raise RuntimeError("Capture backend did not release in time")
