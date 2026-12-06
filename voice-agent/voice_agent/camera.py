"""Camera sources.

- StationCamera: live robot camera(s) read from NormaCore Station's usbvideo queues. Station owns
                 the robot's USB cameras, so they are not /dev/video* devices; this is the camera
                 to use on the real robot (the same frames Station records and feeds the VLA).
- Camera:        live webcam via OpenCV.
- DatasetCamera: random frame from a LeRobot dataset on the HF Hub (image stored in parquet),
                 for testing the agent without the robot.

All expose the same interface: name, last, read(), capture(), get(frame_id), close().
StationCamera also has several named views (e.g. table + wrist): capture(view), read(view).

Check the Station cameras from a shell:  uv run python -m voice_agent.camera --save /tmp/cams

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


def _env_views(spec: str) -> dict[str, str]:
    """"table=Trust,wrist=USB Camera" -> {"table": "Trust", "wrist": "USB Camera"} (order kept)."""
    views: dict[str, str] = {}
    for part in spec.split(","):
        if part.strip():
            name, _, match = part.partition("=")
            views[name.strip()] = (match or name).strip()
    if not views:
        raise ValueError(f"no camera views in {spec!r}")
    return views


class StationCamera(_FrameStore):
    """Live robot cameras from NormaCore Station (`station --tcp`, port 8888).

    Station streams each USB camera into a queue `<instance>/usbvideo/<md5 of camera id>`; the live
    queues are listed in `inference-states`. The camera id contains the USB bus/device number, so
    the queue changes when a camera is re-plugged: views are therefore matched by product name
    (case-insensitive substring of product / manufacturer / unique id / queue), and the matching
    queue with the newest frame wins.

    views: {"table": "Trust", "wrist": "USB Camera"}. The first view is the main one: its frames are
    the ones Claude points at for vla_execute, and read() without a view returns it.
    """

    def __init__(
        self,
        views: dict[str, str] | None = None,
        server: str = "localhost",
        max_width: int = 1024,
        display_size: int = 672,
        max_age_s: float = 2.0,
        timeout_s: float = 5.0,
        norma_core: str | None = None,
    ) -> None:
        super().__init__()
        import asyncio
        import logging
        import os
        import sys
        from pathlib import Path

        nc = Path(norma_core or os.getenv("NORMA_CORE", Path.home() / "norma-core")).expanduser()
        for p in (nc / "software/station/shared", nc):
            if str(p) not in sys.path:
                sys.path.insert(0, str(p))
        try:
            from station_py import new_station_client
            from target.gen_python.protobuf.drivers.usbvideo import usbvideo
            from target.gen_python.protobuf.station import drivers, inference
        except ImportError as e:
            raise RuntimeError(f"cannot import the Station client from {nc} (set NORMA_CORE): {e}") from e
        self._usbvideo, self._drivers, self._inference = usbvideo, drivers, inference

        self.views = dict(views or {"table": "Trust", "wrist": "USB Camera"})
        self.name = next(iter(self.views))
        self.server = server
        self.max_width, self.display_size = max_width, display_size
        self.max_age_s, self.timeout_s = max_age_s, timeout_s
        self._queues: dict[str, str] = {}  # view -> queue, re-resolved when it goes stale

        self._loop = asyncio.new_event_loop()
        threading.Thread(target=self._loop.run_forever, daemon=True, name="station-camera").start()
        quiet = logging.getLogger("voice_agent.station_camera")
        quiet.setLevel(logging.CRITICAL)  # station_py logs every reconnect attempt
        try:
            self._client = self._call(new_station_client(server, quiet), timeout_s + 1)
        except Exception as e:
            self._loop.call_soon_threadsafe(self._loop.stop)
            raise RuntimeError(f"cannot connect to Station at {server}:8888 ({e!r}); is `station --tcp` running?") from e

    # ------------------------------------------------------------------ station reads
    def _call(self, coro, timeout: float | None = None):
        import asyncio

        return asyncio.run_coroutine_threadsafe(coro, self._loop).result(timeout or self.timeout_s + 1)

    async def _last(self, queue: str, n: int) -> list[bytes]:
        """The newest n entries of a queue, oldest first."""
        import asyncio

        qr = self._client.read_from_tail(queue, offset=(n - 1).to_bytes(8, "little"), limit=n, step=1, buf_size=n)
        out: list[bytes] = []
        while len(out) < n:
            e = await asyncio.wait_for(qr.data.get(), timeout=self.timeout_s)
            if e is None:
                if not out and qr.err:
                    raise RuntimeError(f"Station read {queue}: {qr.err}")
                break
            out.append(bytes(e.Data))
        return out

    def _parse(self, raw: bytes) -> dict[str, Any]:
        env = self._usbvideo.RxEnvelopeReader(memoryview(raw))
        cam = env.get_camera()
        d: dict[str, Any] = {"type": env.get_type().name, "product": cam.get_product(),
                             "manufacturer": cam.get_manufacturer(), "unique_id": cam.get_unique_id()}
        if env.get_type() == self._usbvideo.RxEnvelopeType.ET_FRAMES:
            fr = env.get_frames()
            data = fr.get_frames_data()
            stamps = fr.get_stamps()
            if data:
                fmt = fr.get_format()
                d.update(kind=fmt.get_kind().name, width=fmt.get_width(), height=fmt.get_height(), data=bytes(data[-1]),
                         age_s=(time.monotonic_ns() - stamps[-1].get_monotonic_stamp_ns()) / 1e9 if stamps else None)
        return d

    async def _status(self, queue: str) -> dict[str, Any]:
        """Camera identity + newest frame of one queue (data/age missing when it has no recent frames)."""
        entries = [self._parse(r) for r in await self._last(queue, 4)]
        if not entries:
            return {"queue": queue, "type": "EMPTY", "product": "", "manufacturer": "", "unique_id": ""}
        st = {**entries[-1], "queue": queue}
        st.pop("data", None)
        if entries[-1]["type"] in ("ET_FRAMES", "ET_CAPTURE_SESSION", "ET_COMMAND", "ET_COMMAND_SUCCESS"):
            frame = next((e for e in reversed(entries) if "data" in e), None)
            if frame:
                st.update(frame, type="ET_FRAMES", queue=queue)
        return st

    async def _camera_queues(self) -> list[str]:
        latest = await self._last("inference-states", 1)
        if not latest:
            raise RuntimeError("Station has no inference-states yet")
        rx = self._inference.InferenceRxReader(memoryview(latest[0]))
        want = self._drivers.QueueDataType.QDT_USB_VIDEO_FRAMES
        return [e.get_queue() for e in rx.get_entries() if e.get_type() == want]

    async def _cameras(self) -> list[dict[str, Any]]:
        out = []
        for q in await self._camera_queues():
            try:
                out.append(await self._status(q))
            except Exception as e:
                out.append({"queue": q, "type": f"read error: {e}", "product": "", "manufacturer": "", "unique_id": ""})
        return out

    @staticmethod
    def _matches(st: dict[str, Any], match: str) -> bool:
        m = match.lower()
        return any(m in str(st.get(k, "")).lower() for k in ("product", "manufacturer", "unique_id", "queue"))

    @staticmethod
    def _describe(st: dict[str, Any]) -> str:
        if st.get("data") is not None or st["type"] == "ET_FRAMES":
            age = st.get("age_s")
            return f"{st['product'] or '?'} [{st['unique_id']}] last frame {age:.1f}s ago" if age is not None else st["product"]
        return f"{st['product'] or '?'} [{st['unique_id']}] {st['type']}"

    async def _latest(self, view: str) -> dict[str, Any]:
        if view not in self.views:
            raise ValueError(f"unknown camera view {view!r}; views: {', '.join(self.views)}")
        match = self.views[view]
        q = self._queues.get(view)
        if q:
            st = await self._status(q)
            if "data" in st and st["age_s"] is not None and st["age_s"] <= self.max_age_s:
                return st
        # (re)resolve: the camera may have been re-plugged into a new queue
        self._queues.pop(view, None)
        cams = await self._cameras()
        hits = [c for c in cams if self._matches(c, match)]
        live = sorted((c for c in hits if "data" in c and c.get("age_s") is not None), key=lambda c: c["age_s"])
        if live and live[0]["age_s"] <= self.max_age_s:
            self._queues[view] = live[0]["queue"]
            return live[0]
        seen = "; ".join(self._describe(c) for c in cams) or "none"
        if not hits:
            raise RuntimeError(f"no Station camera matches {match!r} (view {view!r}). Station cameras: {seen}")
        raise RuntimeError(
            f"Station camera {match!r} (view {view!r}) has no live frames: {'; '.join(self._describe(c) for c in hits)}. "
            "If it was re-plugged, restart Station (it ignores cameras it failed to open); "
            "check `grep usbvideo ~/tools/station/run.log`.")

    # ------------------------------------------------------------------ camera interface
    def _decode(self, st: dict[str, Any]) -> np.ndarray:
        if st.get("kind") != "FF_JPEG":
            raise RuntimeError(f"Station camera frames are {st.get('kind')}; set usb-video to mjpeg in station.yaml")
        img = cv2.imdecode(np.frombuffer(st["data"], np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError("cannot decode the Station camera JPEG")
        h, w = img.shape[:2]
        if w > self.max_width:
            img = cv2.resize(img, (self.max_width, int(h * self.max_width / w)), interpolation=cv2.INTER_AREA)
        return img

    def read(self, view: str | None = None) -> np.ndarray:
        """Newest BGR frame of a view (default: the main view)."""
        return self._decode(self._call(self._latest(view or self.name)))

    def capture(self, view: str | None = None) -> Frame:
        view = view or self.name
        st = self._call(self._latest(view))
        img = self._decode(st)
        scale = max(1.0, self.display_size / max(img.shape[:2]))  # small (e.g. 224 px) frames are upscaled for Claude
        meta = {"source": "station", "view": view, "camera_product": st["product"],
                "camera_id": st["unique_id"], "frame_age_s": round(st["age_s"], 3)}
        return self._remember(Frame(uuid.uuid4().hex[:8], img, time.time(), scale, meta))

    def cameras(self) -> list[dict[str, Any]]:
        """Every camera queue Station lists, with its newest status (for diagnostics)."""
        return [{k: v for k, v in c.items() if k != "data"} for c in self._call(self._cameras(), 30)]

    def close(self) -> None:
        import asyncio

        async def _shutdown() -> None:
            try:
                self._client.close_connection()
            except Exception:
                pass
            tasks = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

        try:
            self._call(_shutdown(), 5)
        except Exception:
            pass
        self._loop.call_soon_threadsafe(self._loop.stop)

    @classmethod
    def from_env(cls) -> "StationCamera":
        import os

        return cls(
            views=_env_views(os.getenv("STATION_CAMERAS", "table=Trust,wrist=USB Camera")),
            server=os.getenv("STATION_SERVER", "localhost"),
            max_width=int(os.getenv("CAMERA_MAX_WIDTH", "1024")),
            display_size=int(os.getenv("STATION_DISPLAY_SIZE", "672")),
            max_age_s=float(os.getenv("STATION_CAMERA_MAX_AGE_S", "2")),
        )


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    from dotenv import load_dotenv

    ap = argparse.ArgumentParser(description="List Station's cameras and grab one frame per view.")
    ap.add_argument("--save", type=Path, help="folder to write <view>.jpg into")
    a = ap.parse_args()
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    cam = StationCamera.from_env()
    print(f"Station {cam.server}: views {cam.views}")
    for c in cam.cameras():
        live = f"{c['width']}x{c['height']} {c['age_s']:.1f}s old" if c.get("age_s") is not None else "-"
        print(f"  {c['type']:<24} {c['product'] or '?':<22} {c['unique_id']:<15} {live:<20} {c['queue'][-32:]}")
    for v in cam.views:
        try:
            f = cam.capture(v)
            print(f"view {v}: OK {f.size[0]}x{f.size[1]} ({f.meta['camera_product']}, {f.meta['frame_age_s']}s old)")
            if a.save:
                a.save.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(a.save / f"{v}.jpg"), f.image)
        except Exception as e:
            print(f"view {v}: FAILED {e}")
    cam.close()
