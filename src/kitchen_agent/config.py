"""Static task setup: what's on the table, what the gestures mean. Edit this on site."""

from __future__ import annotations

import os

# Items the arm can pick, each from its own fixed supply spot on the table.
ITEMS = {
    "black_tea": "black tea bag (in the left tray)",
    "green_tea": "green tea bag (in the middle tray)",
    "sugar": "sugar cube (in the right bowl)",
}

# Where the arm can put things.
TARGETS = {
    "cup": "the user's mug",
    "tray": "back to the item's own supply spot",
}

# Gesture -> request. "stop" and "confirm"/"deny" are handled by the input layer, not the planner.
GESTURE_TASKS = {
    "one": "Make me a cup of black tea, no sugar.",
    "two": "Make me black tea with one sugar cube.",
    "three": "Make me green tea with two sugar cubes.",
}

GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
VISION_MODEL = os.environ.get("GEMINI_VISION_MODEL", GEMINI_MODEL)
SPEECH_LANGUAGE = os.environ.get("AGENT_LANGUAGE", "English")

MAX_STEPS = 30            # hard cap on planner turns per request
MAX_ATTEMPTS_PER_ITEM = 3 # guardrail: picks of the same item before we refuse and ask for a human
