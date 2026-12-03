"""Camera sources.

- Camera:        live webcam via OpenCV.
- DatasetCamera: random frame from a LeRobot dataset on the HF Hub (image stored in parquet),
                 for testing the agent without the robot.

Both expose the same interface: name, last, read(), capture(), get(frame_id), close().

A Frame holds the *native* image (what the VLA policy sees) plus a display scale: the image
sent to Claude is upscaled by `display_scale` so small frames (e.g. 224x224) are easier to
point at. Claude's (x, y) is in display pixels; tools.py maps it back to native pixels.
"""

from __future__ import annotations

import base64
import random
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np


@dataclass
class Frame:
    frame_id: str
    image: np.ndarray  # native BGR uint8
    timestamp: float
    display_scale: float = 1.0
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def size(self) -> tuple[int, int]:
        """Native (width, height)."""
        h, w = self.image.shape[:2]
        return w, h

    @property
    def display_size(self) -> tuple[int, int]:
        w, h = self.size
        return round(w * self.display_scale), round(h * self.display_scale)

    @property
    def display_image(self) -> np.ndarray:
        if self.display_scale == 1.0:
            return self.image
        return cv2.resize(self.image, self.display_size, interpolation=cv2.INTER_CUBIC)

    def to_native(self, x: int, y: int) -> tuple[int, int]:
        w, h = self.size
        return (min(w - 1, int(x / self.display_scale)), min(h - 1, int(y / self.display_scale)))

    def jpeg_b64(self, quality: int = 90) -> str:
        ok, buf = cv2.imencode(".jpg", self.display_image, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise RuntimeError("JPEG encode failed")
        return base64.b64encode(buf.tobytes()).decode()


class _FrameStore:
    def __init__(self) -> None:
        self._frames: dict[str, Frame] = {}
        self.last: Frame | None = None

    def _remember(self, f: Frame) -> Frame:
        self._frames[f.frame_id] = f
        if len(self._frames) > 20:  # keep a small history
            self._frames.pop(next(iter(self._frames)))
        self.last = f
        return f

    def get(self, frame_id: str | None) -> Frame | None:
        return self._frames.get(frame_id) if frame_id else self.last


class Camera(_FrameStore):
    """Live webcam."""

    def __init__(self, index: int = 0, max_width: int = 1024, name: str = "table") -> None:
        super().__init__()
        self.name = name
        self.max_width = max_width
        self._cap = cv2.VideoCapture(index)
        if not self._cap.isOpened():
            raise RuntimeError(f"cannot open camera index {index}")
        self._lock = threading.Lock()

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
        return self._remember(Frame(uuid.uuid4().hex[:8], self.read(), time.time()))

    def close(self) -> None:
        self._cap.release()


class DatasetCamera(_FrameStore):
    """Random frame from a LeRobot (v2.x, images-in-parquet) dataset on the HF Hub.

    Episodes are downloaded lazily (and cached by huggingface_hub) the first time they are drawn.
    The scene stays fixed until new_scene() is called (main.py calls it at every user turn), so a
    "check the result" capture within one turn sees the same scene instead of a random new one.
    read() returns the current scene's image (a dataset has no "live" view).
    """

    def __init__(
        self,
        repo_id: str,
        image_key: str = "observation.images.third_person",
        display_size: int = 672,
        name: str = "third_person",
        seed: int | None = None,
        frame_mode: str = "random",
    ) -> None:
        super().__init__()
        import json

        from huggingface_hub import hf_hub_download

        self.repo_id = repo_id
        self.image_key = image_key
        self.name = name
        self.display_size = display_size
        if frame_mode not in ("random", "start"):
            raise ValueError("frame_mode must be 'random' or 'start'")
        self.frame_mode = frame_mode  # "start" = first ~5% of an episode (arm not yet in the way)
        self._rng = random.Random(seed)
        self._hf_hub_download = hf_hub_download
        self._cache: dict[int, list[dict[str, Any]]] = {}
        self._lock = threading.Lock()

        info = json.load(open(hf_hub_download(repo_id, "meta/info.json", repo_type="dataset")))
        if info["features"].get(image_key, {}).get("dtype") != "image":
            raise ValueError(f"{repo_id}: feature {image_key!r} is not an image stored in parquet")
        self.total_episodes = int(info["total_episodes"])
        self.chunks_size = int(info.get("chunks_size", 1000))
        self.data_path = info["data_path"]

    def _episode_rows(self, ep: int) -> list[dict[str, Any]]:
        if ep not in self._cache:
            import pyarrow.parquet as pq

            rel = self.data_path.format(episode_chunk=ep // self.chunks_size, episode_index=ep)
            path = self._hf_hub_download(self.repo_id, rel, repo_type="dataset")
            cols = [self.image_key, "frame_index", "task_index"]
            self._cache[ep] = pq.read_table(path, columns=cols).to_pylist()
        return self._cache[ep]

    def new_scene(self) -> None:
        self._scene = None

    def capture(self) -> Frame:
        if getattr(self, "_scene", None) is not None:
            return self._scene
        with self._lock:
            ep = self._rng.randrange(self.total_episodes)
            rows = self._episode_rows(ep)
            n = len(rows) if self.frame_mode == "random" else max(1, len(rows) // 20)
            row = rows[self._rng.randrange(n)]
        img = cv2.imdecode(np.frombuffer(row[self.image_key]["bytes"], np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"cannot decode image (episode {ep})")
        scale = self.display_size / max(img.shape[:2])
        meta = {"source": self.repo_id, "episode": ep, "frame_index": row["frame_index"],
                "task_index": row["task_index"]}
        self._scene = self._remember(Frame(uuid.uuid4().hex[:8], img, time.time(), max(scale, 1.0), meta))
        return self._scene

    def read(self) -> np.ndarray:
        if self.last is None:
            return self.capture().image
        return self.last.image

    def close(self) -> None:
        pass
