"""Camera capture. Frames are resized so the pixel coordinates Claude reports match
exactly the frame handed to the VLA policy."""

from __future__ import annotations

import base64
import threading
import time
import uuid
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Frame:
    frame_id: str
    image: np.ndarray  # BGR uint8
    timestamp: float

    @property
    def size(self) -> tuple[int, int]:
        h, w = self.image.shape[:2]
        return w, h

    def jpeg_b64(self, quality: int = 85) -> str:
        ok, buf = cv2.imencode(".jpg", self.image, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise RuntimeError("JPEG encode failed")
        return base64.b64encode(buf.tobytes()).decode()


class Camera:
    def __init__(self, index: int = 0, max_width: int = 1024, name: str = "table") -> None:
        self.name = name
        self.max_width = max_width
        self._cap = cv2.VideoCapture(index)
        if not self._cap.isOpened():
            raise RuntimeError(f"cannot open camera index {index}")
        self._lock = threading.Lock()
        self._frames: dict[str, Frame] = {}
        self.last: Frame | None = None

    def read(self) -> np.ndarray:
        """Fresh BGR frame, resized to max_width."""
        with self._lock:
            for _ in range(2):  # drop buffered stale frames
                self._cap.grab()
            ok, img = self._cap.read()
        if not ok or img is None:
            raise RuntimeError("camera read failed")
        h, w = img.shape[:2]
        if w > self.max_width:
            img = cv2.resize(img, (self.max_width, int(h * self.max_width / w)), interpolation=cv2.INTER_AREA)
        return img

    def capture(self) -> Frame:
        f = Frame(uuid.uuid4().hex[:8], self.read(), time.time())
        self._frames[f.frame_id] = f
        if len(self._frames) > 20:  # keep a small history
            self._frames.pop(next(iter(self._frames)))
        self.last = f
        return f

    def get(self, frame_id: str | None) -> Frame | None:
        return self._frames.get(frame_id) if frame_id else self.last

    def close(self) -> None:
        self._cap.release()
