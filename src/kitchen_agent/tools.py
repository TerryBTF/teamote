"""The tool interface between the planner (LLM or rules) and the robot, plus safety guardrails.

Guardrails are enforced in code, not just in the prompt:
- no arm motion before the user confirmed the plan (ask_confirm -> yes)
- a STOP (✋ / Ctrl+C) blocks all further motion
- at most MAX_ATTEMPTS_PER_ITEM picks of the same item
- finish(success=true) is refused unless look() was called after the last motion
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

from .config import ITEMS, MAX_ATTEMPTS_PER_ITEM, TARGETS

TOOL_SPECS = [
    {
        "name": "look",
        "description": "Take a photo with the overhead table camera and get a structured description: "
                       "mug presence/orientation/contents, how many of each item are left at the supply spots, "
                       "loose items on the table. Call before planning and after every pick/place to verify.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "ask_confirm",
        "description": "Speak a short question to the remote user and wait for a thumbs-up (yes) or open palm (no). "
                       "Required once, before the first arm motion, stating the exact plan.",
        "parameters": {"type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"]},
    },
    {
        "name": "pick",
        "description": "Pick one item from its fixed supply spot. Returns ok=false if nothing was grasped.",
        "parameters": {"type": "object", "properties": {"item": {"type": "string", "enum": list(ITEMS)}},
                       "required": ["item"]},
    },
    {
        "name": "place_into",
        "description": "Release the held item into a target. "
                       + "; ".join(f"{k} = {v}" for k, v in TARGETS.items()),
        "parameters": {"type": "object", "properties": {"target": {"type": "string", "enum": list(TARGETS)}},
                       "required": ["target"]},
    },
    {
        "name": "go_home",
        "description": "Move the arm to its safe resting pose.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "say",
        "description": "Speak a short status update to the remote user (one sentence).",
        "parameters": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
    },
    {
        "name": "finish",
        "description": "End the task. success=true only if the last look() shows the mug contains what was requested.",
        "parameters": {"type": "object",
                       "properties": {"success": {"type": "boolean"}, "summary": {"type": "string"}},
                       "required": ["success", "summary"]},
    },
]

MOTION_TOOLS = {"pick", "place_into", "go_home"}


@dataclass
class ToolCall:
    name: str
    args: dict
    id: str | None = None


@dataclass
class ToolBox:
    robot: object
    perception: object
    speaker: object
    confirmer: object
    stop_event: threading.Event = field(default_factory=threading.Event)
    confirmed: bool = False
    done: bool = False
    success: bool | None = None
    summary: str = ""
    attempts: dict[str, int] = field(default_factory=dict)
    step: int = 0
    last_motion_step: int = -1
    last_look_step: int = -1

    def call(self, c: ToolCall) -> dict:
        self.step += 1
        try:
            return self._call(c)
        except Exception as e:  # tool errors go back to the planner, they don't crash the loop
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}

    def _call(self, c: ToolCall) -> dict:
        a = c.args or {}
        if self.done:
            return {"ok": False, "error": "task already finished"}
        if c.name in MOTION_TOOLS and self.stop_event.is_set():
            return {"ok": False, "error": "STOPPED by the user; no more motion allowed", "stopped": True}
        if c.name in ("pick", "place_into") and not self.confirmed:
            return {"ok": False, "error": "refused: confirm the plan with ask_confirm before moving the arm"}

        if c.name == "look":
            self.last_look_step = self.step
            return {"ok": True, "scene": self.perception.look()}
        if c.name == "ask_confirm":
            q = a.get("question", "")
            self.speaker.say(q)
            yes = self.confirmer.confirm(q)
            self.confirmed = self.confirmed or yes
            return {"ok": True, "answer": "yes" if yes else "no"}
        if c.name == "pick":
            item = a.get("item")
            if item not in ITEMS:
                return {"ok": False, "error": f"unknown item {item!r}; valid: {list(ITEMS)}"}
            n = self.attempts.get(item, 0)
            if n >= MAX_ATTEMPTS_PER_ITEM:
                return {"ok": False, "error": f"refused: already tried {item} {n} times; ask a human for help"}
            self.attempts[item] = n + 1
            self.last_motion_step = self.step
            return self.robot.pick(item)
        if c.name == "place_into":
            target = a.get("target")
            if target not in TARGETS:
                return {"ok": False, "error": f"unknown target {target!r}; valid: {list(TARGETS)}"}
            self.last_motion_step = self.step
            return self.robot.place_into(target)
        if c.name == "go_home":
            self.last_motion_step = self.step
            return self.robot.go_home()
        if c.name == "say":
            return self.speaker.say(a.get("text", ""))
        if c.name == "finish":
            success = bool(a.get("success"))
            if success and self.last_look_step < self.last_motion_step:
                return {"ok": False, "error": "refused: call look() to verify the result after the last motion"}
            self.done, self.success, self.summary = True, success, a.get("summary", "")
            return {"ok": True}
        return {"ok": False, "error": f"unknown tool {c.name!r}"}
