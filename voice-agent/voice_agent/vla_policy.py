"""VLA policy interface. Subclass `VLAPolicy` and implement `execute()`.

Claude calls the `vla_execute` tool with:
    instruction : natural-language task, e.g. "pick up the red cup"
    and, depending on the policy's `target` mode:
    x, y        : (target = "point") pixel coordinates of the grasp point in the camera frame Claude
                  just saw (origin top-left, x to the right, y down, size = request.image_size)
    side        : (target = "side") which slot to pick from, one of the policy's `sides`, e.g.
                  "left" / "right" as seen in the table camera image

Your implementation receives a `VLARequest` and runs the closed-loop control until
done / timeout / stop. It runs in a worker thread, so blocking code is fine.

Select your implementation with env VLA_POLICY="my_module:MyPolicy".
"""

from __future__ import annotations

import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np


@dataclass
class VLARequest:
    instruction: str
    """Language prompt for the policy, written by Claude."""
    target_xy: Optional[tuple[int, int]]
    """Grasp point in pixels, in the frame `frame` (i.e. image_size coordinates); None in side mode."""
    image_size: tuple[int, int]
    """(width, height) of the frame the point refers to."""
    frame: Optional[np.ndarray]
    """BGR uint8 image Claude pointed in (may be None if no frame captured yet)."""
    frame_id: Optional[str]
    camera: str = "table"
    max_duration_s: float = 60.0
    log_dir: Optional[Path] = None
    """Per-call trace folder (logs/<run>/vla/<call_id>/). Write your own debug output here:
    per-step frames, actions, joint states, etc. None if tracing is off."""
    side: Optional[str] = None
    """Side mode only: the slot Claude chose, e.g. "left" / "right" (as seen in the camera image)."""

    @property
    def target_xy_normalized(self) -> tuple[float, float] | None:
        if self.target_xy is None:
            return None
        w, h = self.image_size
        return self.target_xy[0] / w, self.target_xy[1] / h


@dataclass
class VLAResult:
    success: bool
    message: str
    """Short human-readable outcome; Claude reads this and decides what to do next."""
    duration_s: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)


GetFrame = Callable[[], np.ndarray]
"""Returns a fresh BGR frame (same camera, same resize as Claude sees)."""


class VLAPolicy(ABC):
    """Base class. Implement `execute`; optionally override `load` / `shutdown`.

    target: what Claude gives vla_execute besides the instruction. "point" = a grasp pixel (x, y);
    "side" = one of `sides` (e.g. a replay policy with one recorded trajectory per slot)."""

    target: str = "point"
    sides: tuple[str, ...] = ()

    def __init__(self) -> None:
        self._stop = threading.Event()
        self._busy = threading.Lock()

    # ---- lifecycle -------------------------------------------------------
    def load(self) -> None:
        """Load weights, connect to Station, etc. Called once at startup."""

    def shutdown(self) -> None:
        """Called once on exit. Leave the arm in a safe state (hold/home, don't just drop torque)."""

    # ---- control ---------------------------------------------------------
    @abstractmethod
    def execute(self, req: VLARequest, get_frame: GetFrame, should_stop: Callable[[], bool]) -> VLAResult:
        """Run the policy until the task is done, `req.max_duration_s` passes, or should_stop() is True.

        Typical loop:
            t0 = time.time()
            while not should_stop() and time.time() - t0 < req.max_duration_s:
                img = get_frame()                       # + joint state from Station
                action = model(img, state, req.instruction, req.target_xy_normalized)
                send_to_station(action)                 # respect max-delta-ticks safety limits
                if done(...): return VLAResult(True, "grasped object", ...)
            return VLAResult(False, "timeout" / "stopped", ...)
        """

    def stop(self) -> None:
        """Request the running `execute` to stop (Ctrl+C / emergency)."""
        self._stop.set()

    def run(self, req: VLARequest, get_frame: GetFrame) -> VLAResult:
        """Called by the tool layer. Serialises calls and handles stop/timing. Don't override."""
        if not self._busy.acquire(blocking=False):
            return VLAResult(False, "policy is already running; wait for it to finish")
        self._stop.clear()
        t0 = time.time()
        try:
            res = self.execute(req, get_frame, self._stop.is_set)
        except Exception as e:  # report to Claude instead of crashing the agent
            res = VLAResult(False, f"policy error: {type(e).__name__}: {e}")
        finally:
            self._busy.release()
        res.duration_s = round(time.time() - t0, 2)
        return res


class DummyVLAPolicy(VLAPolicy):
    """Does not move the robot. Lets you test voice + Claude + camera end to end."""

    def execute(self, req: VLARequest, get_frame: GetFrame, should_stop: Callable[[], bool]) -> VLAResult:
        for _ in range(20):  # ~2 s of fake work
            if should_stop():
                return VLAResult(False, "stopped")
            time.sleep(0.1)
        return VLAResult(
            True,
            f"[dummy] would execute '{req.instruction}' at "
            f"{'side ' + str(req.side) if req.side else 'pixel ' + str(req.target_xy)} "
            f"of {req.image_size[0]}x{req.image_size[1]} frame; no robot motion",
        )


def load_policy(spec: str | None) -> VLAPolicy:
    """spec = 'module.path:ClassName' or empty for DummyVLAPolicy."""
    if not spec:
        return DummyVLAPolicy()
    import importlib

    mod_name, _, cls_name = spec.partition(":")
    cls = getattr(importlib.import_module(mod_name), cls_name)
    policy = cls()
    if not isinstance(policy, VLAPolicy):
        raise TypeError(f"{spec} is not a VLAPolicy subclass")
    return policy
