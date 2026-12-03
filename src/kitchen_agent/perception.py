"""look(): turn the table camera image into a structured scene the planner can reason about.

SimPerception reads the simulated world. GeminiPerception sends a camera frame to a Gemini
vision model and asks for JSON in the same shape, so the planner code is identical in both.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

from .config import ITEMS, VISION_MODEL
from .world import World

log = logging.getLogger("kitchen_agent.perception")

SCENE_SCHEMA = {
    "type": "object",
    "properties": {
        "cup": {
            "type": "object",
            "properties": {
                "present": {"type": "boolean"},
                "upright": {"type": "boolean"},
                "location": {"type": "string", "description": "left | center | right | unknown"},
                "contents": {"type": "array", "items": {"type": "string", "enum": list(ITEMS)}},
            },
            "required": ["present", "upright", "location", "contents"],
        },
        "supplies": {
            "type": "object",
            "properties": {k: {"type": "integer"} for k in ITEMS},
            "required": list(ITEMS),
        },
        "loose_items_on_table": {"type": "array", "items": {"type": "string", "enum": list(ITEMS)}},
        "gripper_holding": {"type": "string", "nullable": True, "enum": list(ITEMS)},
        "notes": {"type": "string", "description": "anything unusual, e.g. blocked view, spill"},
    },
    "required": ["cup", "supplies", "loose_items_on_table", "notes"],
}

VISION_PROMPT = f"""You are the eyes of a robot arm in a kitchen. Look at this overhead photo of the table.
Report what you see as JSON with this exact schema: {json.dumps(SCENE_SCHEMA)}

Objects:
{chr(10).join(f"- {k}: {v}" for k, v in ITEMS.items())}
- cup: the user's mug. "contents" lists tea bags / sugar cubes visibly inside it.

Count only what you can actually see. If unsure, say so in "notes" rather than guessing.
"""


class SimPerception:
    def __init__(self, world: World):
        self.w = world

    def look(self) -> dict:
        return self.w.scene()


class Camera:
    """OpenCV capture. Station must NOT be holding the camera (set usb-video.enabled: false)."""

    def __init__(self, source: str | int):
        import cv2
        self.cv2 = cv2
        self.cap = cv2.VideoCapture(int(source) if str(source).isdigit() else source)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open camera {source!r} (is Station holding it?)")
        import threading
        self.lock = threading.Lock()   # the agent's look() and the app's live view share the device

    def jpeg(self, quality: int = 85, flush: int = 3) -> bytes:
        with self.lock:
            for _ in range(flush):       # flush stale buffered frames
                self.cap.grab()
            ok, frame = self.cap.read()
        if not ok:
            raise RuntimeError("camera read failed")
        ok, buf = self.cv2.imencode(".jpg", frame, [self.cv2.IMWRITE_JPEG_QUALITY, quality])
        return buf.tobytes()


class ImageFile:
    """Use a still photo instead of a live camera (for testing the vision prompt)."""

    def __init__(self, path: str):
        self.path = Path(path)

    def jpeg(self) -> bytes:
        return self.path.read_bytes()


class GeminiPerception:
    def __init__(self, camera, client, save_dir: Path | None = None):
        self.camera = camera
        self.client = client
        self.save_dir = save_dir
        self.n = 0

    def look(self) -> dict:
        from google.genai import types

        img = self.camera.jpeg()
        self.n += 1
        if self.save_dir:
            self.save_dir.mkdir(parents=True, exist_ok=True)
            (self.save_dir / f"look_{self.n:02d}.jpg").write_bytes(img)
        t0 = time.time()
        resp = self.client.models.generate_content(
            model=VISION_MODEL,
            contents=[types.Part.from_bytes(data=img, mime_type="image/jpeg"), VISION_PROMPT],
            config=types.GenerateContentConfig(response_mime_type="application/json", temperature=0.0),
        )
        try:
            scene = json.loads(resp.text)
        except (json.JSONDecodeError, TypeError):
            scene = {"error": "vision model returned non-JSON", "raw": (resp.text or "")[:500]}
        scene["_vision_latency_s"] = round(time.time() - t0, 2)
        if self.save_dir:
            scene["_image"] = f"look_{self.n:02d}.jpg"
        return scene
