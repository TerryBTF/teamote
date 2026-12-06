"""`--planner claude`: the app's gesture/voice input drives the Claude Code agent from voice-agent/.

  gesture order ("Make me green tea, no sugar.")  ─┐
  voice (ElevenLabs STT on the page)               ─┴─► ClaudeBackend.ask(text)
        └─► voice_agent.RobotAgent (Claude Agent SDK) with tools camera_capture, vla_execute, ask_confirm
                 events ──► page bus: timeline (👁 camera, 🤖 VLA, ❓ confirm, 💭 thinking),
                                       robot subtitles + ElevenLabs voice for everything Claude says

Camera and VLA policy come from voice-agent's env settings (CAMERA_SOURCE=station|dataset|webcam,
VLA_POLICY=module:Class, ...), see voice-agent/README.md. The Claude session stays open across
requests, so voice follow-ups keep their context. Traces go to logs/claude/<time>/ (camera frames,
VLA requests, Claude thinking), served to the page under /api/claude/<path>.
"""

from __future__ import annotations

import asyncio
import logging
import os
import queue
import threading
import time
from pathlib import Path
from typing import Callable

log = logging.getLogger("kitchen_agent.claude")

APP_PROMPT = """
You are running inside the TeaMote web app. The user orders either with hand gestures (you get a
short English order like "Make me green tea, no sugar.") or by voice (any language).
- Before the first vla_execute of a request, call ask_confirm with the exact plan in one short
  sentence and wait for the answer. If the answer is no, do not move the arm.
- The arm can only grab the tea packets. If the order mentions sugar, briefly say sugar is not
  available yet and continue with the tea.
- Everything you write is spoken aloud: keep each message to one or two short sentences.
"""


class ClaudeBackend:
    def __init__(self, push: Callable[..., dict], speak: Callable[[str], dict],
                 confirm: Callable[[str], bool], log_root: Path,
                 camera_source: str | None = None, camera_index: int | None = None):
        from voice_agent.agent import RobotAgent
        from voice_agent.tools import build_robot_server
        from voice_agent.trace import RunLog
        from voice_agent.vla_policy import load_policy

        self.push, self._speak, self._confirm = push, speak, confirm
        self._speech: queue.Queue[str] = queue.Queue()   # keeps Claude's sentences in order, off the agent loop
        threading.Thread(target=self._speech_worker, daemon=True, name="claude-tts").start()
        self.log = RunLog(log_root)
        self.camera = _make_camera(camera_source, camera_index)
        self.policy = load_policy(os.getenv("VLA_POLICY"))
        self.policy.load()
        self.session: dict = {}
        server, names = build_robot_server(self.camera, self.policy, self.log,
                                           float(os.getenv("VLA_MAX_DURATION_S", "60")),
                                           confirm=self._confirm_cb, session=self.session)
        self.model = os.getenv("CLAUDE_MODEL", "claude-opus-5-5")
        self.agent = RobotAgent(server, names, model=self.model, log=self.log, extra_prompt=APP_PROMPT,
                                target_mode=getattr(self.policy, "target", "point"))
        self.log.subscribe(self._on_log)
        self.log.event("run_start", model=self.model, policy=type(self.policy).__name__, app=True)

        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_forever, daemon=True, name="claude-loop").start()
        asyncio.run_coroutine_threadsafe(self.agent.__aenter__(), self.loop).result(timeout=120)
        self._run: str | None = None
        self._stats = {}
        log.info("Claude backend ready: model=%s policy=%s camera=%s",
                 self.model, type(self.policy).__name__, type(self.camera).__name__)

    # ------------------------------------------------------------------ one request
    def ask(self, text: str, run_id: str) -> str:
        """Blocking: run one user request through Claude. Called from the app's worker thread."""
        self._run = run_id
        self._stats = {"t0": time.time(), "tool_calls": 0, "vla_success": None}
        self.session["confirmed"] = False
        self.log.new_turn()
        if hasattr(self.camera, "new_scene"):
            self.camera.new_scene()
        self.log.event("user_text", text=text)
        reply = asyncio.run_coroutine_threadsafe(self.agent.ask(text), self.loop).result()
        if reply.startswith(("Not logged in", "Invalid API key")):
            raise RuntimeError("Claude Code is not signed in on this machine. Run "
                               "`uv run python -m kitchen_agent.app.claude_login` (or set ANTHROPIC_API_KEY "
                               "in voice-agent/.env) and restart the app.")
        self._speech.join()                           # spoken reply reaches the page before outcome/idle
        if self._stats["vla_success"] is not None:   # only show ✓/✕ when the arm was actually used
            self._push_agent(event="outcome", success=self._stats["vla_success"], summary=reply,
                             tool_calls=self._stats["tool_calls"],
                             seconds=round(time.time() - self._stats["t0"], 1))
        return reply

    def stop(self) -> None:
        self.policy.stop()
        try:
            asyncio.run_coroutine_threadsafe(self.agent.interrupt(), self.loop).result(timeout=5)
        except Exception:
            pass

    def file(self, rel: str) -> Path | None:
        p = (self.log.dir / rel).resolve()
        return p if str(p).startswith(str(self.log.dir.resolve())) and p.is_file() else None

    # ------------------------------------------------------------------ RunLog -> page events
    def _speech_worker(self) -> None:
        while True:
            text = self._speech.get()
            try:
                self._speak(text)
            except Exception:
                log.exception("speak failed")
            finally:
                self._speech.task_done()

    def _confirm_cb(self, question: str) -> bool:
        self._speech.join()                           # let earlier sentences go out first
        return self._confirm(question)

    def _push_agent(self, **ev):
        self.push(type="agent", run=self._run, **ev)

    def _on_log(self, rec: dict) -> None:
        k = rec["kind"]
        if k == "claude_thinking":
            self._push_agent(event="model_text", text=rec["text"])
        elif k == "claude_text":
            self._speech.put(rec["text"])                 # subtitles + voice, in order
        elif k == "tool_call":
            self._stats["tool_calls"] = self._stats.get("tool_calls", 0) + 1
            self.push(type="mcp", phase="call", run=self._run, id=rec.get("tool_use_id"),
                      name=rec.get("name"), input=rec.get("input"))
        elif k == "tool_result":
            self.push(type="mcp", phase="result", run=self._run, id=rec.get("tool_use_id"),
                      is_error=bool(rec.get("is_error")), text=_result_text(rec.get("content")))
        elif k == "camera_capture":
            self._push_agent(event="tool", name="camera_capture", args={}, image=f"/api/claude/{rec['image']}",
                             result={"ok": True, "frame_id": rec.get("frame_id"), "size": rec.get("size")})
        elif k == "vla_request":                          # page: 🤖 skill + grasp point drawn on the frame
            self._push_agent(event="tool", name="vla_start",
                             args={"instruction": rec.get("instruction"), "xy": rec.get("display_xy"),
                                   "side": rec.get("side")},
                             image=f"/api/claude/{rec['annotated_image']}" if rec.get("annotated_image") else None,
                             result={"ok": True})
        elif k == "vla_result":
            self._stats["vla_success"] = bool(rec.get("success"))
            self._push_agent(event="tool", name="vla_execute", args={},
                             result={"ok": bool(rec.get("success")), "message": rec.get("message"),
                                     "duration_s": rec.get("duration_s")})
        elif k == "ask_confirm":
            self._push_agent(event="tool", name="ask_confirm", args={"question": rec["question"]},
                             result={"ok": True, "answer": rec["answer"]})
        elif k == "error":
            self._push_agent(event="tool", name="error", args={},
                             result={"ok": False, "error": f"{rec.get('source')}: {rec.get('error')}"})


def _result_text(content) -> str:
    """MCP tool result content -> short display text (images shown as [image])."""
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        parts = []
        for c in content:
            if isinstance(c, dict) and c.get("type") == "image":
                parts.append("[image]")
            elif isinstance(c, dict):
                t = str(c.get("text", ""))
                if not t.startswith("[Image: source:"):   # CLI's note with a local file path
                    parts.append(t)
            else:
                parts.append(str(c))
        text = "\n".join(p for p in parts if p)
    else:
        text = "" if content is None else str(content)
    return text if len(text) <= 600 else text[:599] + "…"


def _make_camera(source: str | None = None, index: int | None = None):
    """--claude-camera / --claude-camera-index override CAMERA_SOURCE / CAMERA_INDEX from voice-agent/.env.

    station = the robot's own cameras through NormaCore Station (STATION_CAMERAS picks them);
    dataset = HF dataset frames (no robot); webcam = a local OpenCV camera."""
    from voice_agent.camera import Camera, DatasetCamera, StationCamera

    source = source or os.getenv("CAMERA_SOURCE", "dataset")
    if source == "station":
        return StationCamera.from_env()
    if source == "dataset":
        return DatasetCamera(
            repo_id=os.getenv("DATASET_REPO", "FN8211/Hackthon-OOD"),
            image_key=os.getenv("DATASET_IMAGE_KEY", "observation.images.third_person"),
            display_size=int(os.getenv("DATASET_DISPLAY_SIZE", "672")),
            frame_mode=os.getenv("DATASET_FRAME_MODE", "start"),
        )
    idx = index if index is not None else int(os.getenv("CAMERA_INDEX", "0"))
    return Camera(index=idx, max_width=int(os.getenv("CAMERA_MAX_WIDTH", "1024")))
