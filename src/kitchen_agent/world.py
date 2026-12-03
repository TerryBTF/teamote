"""A tiny simulated kitchen so the agent loop can be developed and tested without the arm.

Scenarios reproduce the "changes" we want to show the judges.
"""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field

from .config import ITEMS


@dataclass
class World:
    supplies: dict[str, int] = field(default_factory=lambda: {"black_tea": 3, "green_tea": 3, "sugar": 5})
    cup_present: bool = True
    cup_upright: bool = True
    cup_location: str = "right"
    cup_contents: list[str] = field(default_factory=list)
    on_table: list[str] = field(default_factory=list)   # dropped items lying loose
    holding: str | None = None
    grasp_fail_rate: float = 0.0
    rng: random.Random = field(default_factory=lambda: random.Random(0), repr=False)

    def scene(self) -> dict:
        """Same shape as what the vision model returns (see perception.SCENE_SCHEMA)."""
        return {
            "cup": {
                "present": self.cup_present,
                "upright": self.cup_upright,
                "location": self.cup_location if self.cup_present else "unknown",
                "contents": list(self.cup_contents),
            },
            "supplies": dict(self.supplies),
            "loose_items_on_table": list(self.on_table),
            "gripper_holding": self.holding,
            "notes": "",
        }

    def snapshot(self) -> dict:
        d = copy.deepcopy(self.scene())
        return d


SCENARIOS = {
    "normal": "Everything in place, empty mug.",
    "cup_has_tea": "Someone already put a black tea bag in the mug.",
    "no_black_tea": "Black tea tray is empty.",
    "no_cup": "No mug on the table.",
    "cup_tipped": "Mug is lying on its side.",
    "flaky_grasp": "First grasp attempts slip (50% failure).",
}


def make_world(scenario: str = "normal", seed: int = 0) -> World:
    w = World(rng=random.Random(seed))
    if scenario == "cup_has_tea":
        w.cup_contents = ["black_tea"]
    elif scenario == "no_black_tea":
        w.supplies["black_tea"] = 0
    elif scenario == "no_cup":
        w.cup_present = False
    elif scenario == "cup_tipped":
        w.cup_upright = False
    elif scenario == "flaky_grasp":
        w.grasp_fail_rate = 0.5
    elif scenario != "normal":
        raise ValueError(f"unknown scenario {scenario!r}; options: {sorted(SCENARIOS)}")
    assert set(w.supplies) == set(ITEMS)
    return w
