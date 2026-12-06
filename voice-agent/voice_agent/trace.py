"""Per-run trace log. Every program start creates one folder:

logs/<YYYYmmdd-HHMMSS>/
├── events.jsonl          # one JSON object per event (machine-readable, the source of truth)
├── trace.md              # same events, human-readable
├── camera/               # every camera_capture frame: t<turn>_<frame_id>.jpg
├── audio/                # t<turn>_user.wav (mic) and t<turn>_reply.wav (TTS)
└── vla/<call_id>/        # request.jpg (frame + grasp point marked), request/result json,
                          # plus anything your VLAPolicy writes to req.log_dir

Event kinds: run_start, user_audio, stt, user_text, claude_thinking, claude_text, tool_call,
tool_result, claude_result, camera_capture, vla_request, vla_result, tts, error, run_end.
"""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np


class RunLog:
    def __init__(self, root: str | Path = "logs") -> None:
        self.dir = Path(root).resolve() / datetime.now().strftime("%Y%m%d-%H%M%S")
        for sub in ("camera", "audio", "vla"):
            (self.dir / sub).mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._events = open(self.dir / "events.jsonl", "a", encoding="utf-8")
        self._md = open(self.dir / "trace.md", "a", encoding="utf-8")
        self._md.write(f"# Run {self.dir.name}\n")
        self.turn = 0
        self._t0 = time.time()
        self._listeners: list = []

    def subscribe(self, fn) -> None:
        """fn(record_dict) is called after every event (e.g. to forward events to a web page)."""
        self._listeners.append(fn)

    # ---- core --------------------------------------------------------------
    def new_turn(self) -> int:
        with self._lock:
            self.turn += 1
            self._md.write(f"\n## Turn {self.turn}\n\n")
            self._md.flush()
        return self.turn

    def event(self, kind: str, **data: Any) -> None:
        rec = {
            "ts": datetime.now().isoformat(timespec="milliseconds"),
            "t_rel_s": round(time.time() - self._t0, 3),
            "turn": self.turn,
            "kind": kind,
            **data,
        }
        line = json.dumps(rec, ensure_ascii=False, default=str)
        with self._lock:
            self._events.write(line + "\n")
            self._events.flush()
            self._md.write(_md_line(rec))
            self._md.flush()
        for fn in self._listeners:
            try:
                fn(rec)
            except Exception:  # a UI problem must never break the robot loop
                pass

    # ---- files -------------------------------------------------------------
    def path(self, *parts: str) -> Path:
        p = self.dir.joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def rel(self, p: Path) -> str:
        return str(p.relative_to(self.dir))

    def save_bytes(self, data: bytes, *parts: str) -> str:
        p = self.path(*parts)
        p.write_bytes(data)
        return self.rel(p)

    def save_image(self, bgr: np.ndarray, *parts: str) -> str:
        p = self.path(*parts)
        cv2.imwrite(str(p), bgr)
        return self.rel(p)

    def close(self) -> None:
        self.event("run_end")
        with self._lock:
            self._events.close()
            self._md.close()


def _md_line(r: dict[str, Any]) -> str:
    k, ts = r["kind"], r["ts"][11:23]
    skip = {"ts", "t_rel_s", "turn", "kind"}
    rest = {key: v for key, v in r.items() if key not in skip}
    if k in ("claude_thinking", "claude_text", "user_text", "stt", "tts"):
        text = rest.pop("text", "")
        extra = f" `{json.dumps(rest, ensure_ascii=False, default=str)}`" if rest else ""
        quoted = "\n".join("> " + ln for ln in str(text).splitlines() or [""])
        return f"- **{ts} {k}**{extra}\n{quoted}\n"
    img = rest.get("image") or rest.get("annotated_image")
    line = f"- **{ts} {k}** `{json.dumps(rest, ensure_ascii=False, default=str)}`\n"
    if img:
        line += f"\n  ![]({img})\n"
    return line


def annotate_side(bgr: np.ndarray, side: str, label: str = "") -> np.ndarray:
    """Copy of the frame labelled with the chosen slot ("left" = the left packet in the box)."""
    img = bgr.copy()
    h = img.shape[0]
    text = f"slot: {side} packet"
    cv2.rectangle(img, (6, h - 46), (20 + 17 * len(text), h - 8), (0, 0, 0), -1)
    cv2.putText(img, text, (14, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    if label:
        cv2.putText(img, label[:60], (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    return img


def annotate_point(bgr: np.ndarray, xy: tuple[int, int], label: str = "") -> np.ndarray:
    """Copy of the frame with the grasp point drawn on it."""
    img = bgr.copy()
    x, y = xy
    cv2.drawMarker(img, (x, y), (0, 0, 255), cv2.MARKER_CROSS, 30, 2)
    cv2.circle(img, (x, y), 12, (0, 0, 255), 2)
    if label:
        cv2.putText(img, label[:60], (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    return img
