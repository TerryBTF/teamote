"""Step-by-step ordering dialog: ☝️ order → pick a tea → pick sugar → the agent looks and asks to confirm.

The dialog only collects the order. Once it is complete it hands a plain-English request to the
agent, whose first ask_confirm() is the "👍 / 👎" step, so the confirmation is grounded in what the
camera actually sees (e.g. "The mug already has a tea bag — just add sugar?").

Each step lists its options with the gesture that picks them; the page draws them from the
`order` events, so this file is the single source of truth for what each gesture means where.
"""

from __future__ import annotations

import re
import threading
from typing import Callable

# step -> options. `gesture` is a MediaPipe GestureRecognizer class name.
STEPS: dict[str, dict] = {
    "tea": {
        "prompt": "Which tea would you like? One finger for black tea, two fingers for green tea.",
        "title": "Which tea?",
        "options": [
            {"value": "black_tea", "label": "Black tea", "gesture": "Pointing_Up", "emoji": "☝️"},
            {"value": "green_tea", "label": "Green tea", "gesture": "Victory", "emoji": "✌️"},
        ],
    },
    "sugar": {
        "prompt": "How much sugar? A fist for none, one finger for one cube, two fingers for two.",
        "title": "Sugar?",
        "options": [
            {"value": 0, "label": "No sugar", "gesture": "Closed_Fist", "emoji": "✊"},
            {"value": 1, "label": "1 cube", "gesture": "Pointing_Up", "emoji": "☝️"},
            {"value": 2, "label": "2 cubes", "gesture": "Victory", "emoji": "✌️"},
        ],
    },
}
START_GESTURE = {"gesture": "Pointing_Up", "emoji": "☝️", "label": "Order a drink"}
STEP_TIMEOUT = 45.0  # seconds without an answer before the order is dropped
CANCEL_LINES = {
    "cancelled": "Okay, no drink for now.",
    "timeout": "I didn't hear back, so I've cancelled the order.",
    "stopped": "Stopped. The order is cancelled.",
}

_WORDS = {"zero": 0, "none": 0, "no": 0, "one": 1, "a": 1, "single": 1, "first": 1,
          "two": 2, "second": 2, "double": 2, "0": 0, "1": 1, "2": 2}


def order_text(tea: str, sugar: int) -> str:
    name = tea.replace("_", " ")
    if not sugar:
        return f"Make me {name}, no sugar."
    return f"Make me {name} with {'one' if sugar == 1 else 'two'} sugar cube{'s' if sugar > 1 else ''}."


def parse_choice(step: str, text: str):
    """Voice/typed answer for a step -> option value, or None if it doesn't fit."""
    s = text.lower()
    if step == "tea":
        if "green" in s:
            return "green_tea"
        if "black" in s:
            return "black_tea"
        nums = [_WORDS[w] for w in re.findall(r"[a-z0-9]+", s) if w in _WORDS and _WORDS[w] in (1, 2)]
        return {1: "black_tea", 2: "green_tea"}.get(nums[0]) if nums else None
    if step == "sugar":
        if re.search(r"\b(no|without|zero|none)\b", s) or "no sugar" in s:
            return 0
        for w in re.findall(r"[a-z0-9]+", s):
            if w in _WORDS and _WORDS[w] in (1, 2):
                return _WORDS[w]
        return None
    return None


class OrderDialog:
    """State machine: idle → tea → sugar → (agent run). Thread-safe; all calls return quickly."""

    def __init__(self, say: Callable[[str], None], push: Callable[..., dict],
                 start_run: Callable[[str, str], str], timeout: float = STEP_TIMEOUT):
        self.say, self.push, self.start_run, self.timeout = say, push, start_run, timeout
        self.lock = threading.RLock()
        self.step = "idle"
        self.order: dict = {}
        self._timer: threading.Timer | None = None

    # ---------------------------------------------------------------- public actions
    def begin(self, source: str = "gesture") -> bool:
        with self.lock:
            if self.step != "idle":
                return False
            self.order = {}
            self.push(type="user", source=source, text="☝️ I'd like a drink")
            self._goto("tea")
            return True

    def choose(self, value, source: str = "gesture") -> bool:
        with self.lock:
            if self.step not in STEPS:
                return False
            opt = next((o for o in STEPS[self.step]["options"] if o["value"] == value), None)
            if opt is None:
                return False
            self.push(type="user", source=source, text=f"{opt['emoji']} {opt['label']}")
            if self.step == "tea":
                self.order["tea"] = value
                self._goto("sugar")
                return True
            self.order["sugar"] = value
            text = order_text(self.order["tea"], value)
            self._goto("idle", announce=False)
        self.start_run(text, "order")
        return True

    def choose_gesture(self, gesture: str, source: str = "gesture") -> bool:
        with self.lock:
            if self.step == "idle":
                return gesture == START_GESTURE["gesture"] and self.begin(source)
            opt = next((o for o in STEPS.get(self.step, {}).get("options", []) if o["gesture"] == gesture), None)
            return bool(opt) and self.choose(opt["value"], source)

    def utterance(self, text: str, source: str = "voice") -> bool:
        """A spoken/typed answer while a step is open. Returns False if it didn't fit the step."""
        with self.lock:
            if self.step not in STEPS:
                return False
            value = parse_choice(self.step, text)
            if value is None:
                self.say("Sorry, I didn't catch that. " + STEPS[self.step]["prompt"])
                return False
            return self.choose(value, source)

    def cancel(self, reason: str = "cancelled", source: str | None = "gesture") -> bool:
        with self.lock:
            if self.step == "idle":
                return False
            if source:
                self.push(type="user", source=source, text="👎 cancel")
            self._goto("idle", announce=False)
            self.push(type="order", step="idle", reason=reason, order=self.order)
        self.say(CANCEL_LINES.get(reason, CANCEL_LINES["cancelled"]))
        return True

    def snapshot(self) -> dict:
        with self.lock:
            return self._event()

    # ---------------------------------------------------------------- internals
    def _event(self) -> dict:
        step = STEPS.get(self.step)
        return {"step": self.step, "order": dict(self.order),
                "title": step["title"] if step else None,
                "options": step["options"] if step else [START_GESTURE]}

    def _goto(self, step: str, announce: bool = True):
        if self._timer:
            self._timer.cancel()
            self._timer = None
        self.step = step
        self.push(type="order", **self._event())
        if step in STEPS:
            if announce:
                self.say(STEPS[step]["prompt"])
            self._timer = threading.Timer(self.timeout, self._expire, args=(step,))
            self._timer.daemon = True
            self._timer.start()

    def _expire(self, step: str):
        with self.lock:
            if self.step != step:
                return
        self.cancel(reason="timeout", source=None)
