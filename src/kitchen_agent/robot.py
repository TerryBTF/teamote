"""Robot skills the agent can call. Two backends:

- SimRobot:     acts on world.World (no hardware).
- StationRobot: real ElRobot follower through NormaCore Station, using src/tactile.py
                (recorded joint poses + gripper "touch" from servo current/position).
                tactile.py is not in this repository, so this backend doesn't run here; the
                demo moves the arm through the Claude planner and voice-agent's VLA_POLICY.

Every skill returns a dict {"ok": bool, ...}. The agent never talks to motors directly.
"""

from __future__ import annotations

import asyncio
import logging
import sys
import time
from pathlib import Path
from typing import Protocol

from .world import World

log = logging.getLogger("kitchen_agent.robot")


class Robot(Protocol):
    def pick(self, item: str) -> dict: ...
    def place_into(self, target: str) -> dict: ...
    def go_home(self) -> dict: ...


class SimRobot:
    def __init__(self, world: World, step_delay: float = 0.0):
        self.w = world
        self.delay = step_delay

    def _wait(self):
        if self.delay:
            time.sleep(self.delay)

    def pick(self, item: str) -> dict:
        self._wait()
        w = self.w
        if w.holding:
            return {"ok": False, "error": f"gripper already holding {w.holding}"}
        if w.supplies.get(item, 0) <= 0:
            return {"ok": False, "error": f"nothing at the {item} pickup spot (gripper closed on air)"}
        w.supplies[item] -= 1
        if w.rng.random() < w.grasp_fail_rate:
            w.on_table.append(item)
            return {"ok": False, "error": "grasp slipped: gripper closed fully, object fell on the table",
                    "gripper": "empty"}
        w.holding = item
        return {"ok": True, "gripper": "holding"}

    def place_into(self, target: str) -> dict:
        self._wait()
        w = self.w
        if not w.holding:
            return {"ok": False, "error": "gripper is empty"}
        item = w.holding
        if target == "cup":
            if not w.cup_present:
                w.on_table.append(item)
                w.holding = None
                return {"ok": False, "error": "released at the cup pose but there was no cup"}
            if not w.cup_upright:
                w.on_table.append(item)
                w.holding = None
                return {"ok": False, "error": "cup is not upright; item landed on the table"}
            w.cup_contents.append(item)
        elif target == "tray":
            w.supplies[item] += 1
        else:
            return {"ok": False, "error": f"unknown target {target}"}
        w.holding = None
        return {"ok": True, "released": item, "at": target}

    def go_home(self) -> dict:
        self._wait()
        return {"ok": True}


class StationRobot:
    """Real follower arm. Skills are sequences of poses recorded with
    `python3 src/tactile.py pose save <name>` (move the follower with the leader during teleop):

        home
        above_<item>, at_<item>        for item in black_tea, green_tea, sugar
        above_cup, at_cup              (at_cup = just above the rim, where we release)
        above_tray_<item>              (optional, to put an item back)

    The gripper "touch" from tactile.grasp() tells us whether we're holding something,
    which is a second check next to the camera.
    """

    def __init__(self, torque_limit: int | None = 400):
        src = Path(__file__).resolve().parent.parent
        if str(src) not in sys.path:
            sys.path.insert(0, str(src))
        import tactile  # noqa: E402  (src/tactile.py)

        self.t = tactile
        self.cfg = tactile.TactileConfig.load()
        self.torque_limit = torque_limit
        self.loop = asyncio.new_event_loop()
        self.arm = self.loop.run_until_complete(tactile.Arm(self.cfg).connect())
        self.grip_pos: int | None = None
        missing = [p for p in self.required_poses() if p not in self.cfg.poses]
        if missing:
            log.warning("poses not recorded yet: %s", missing)

    @staticmethod
    def required_poses() -> list[str]:
        from .config import ITEMS
        poses = ["home", "above_cup", "at_cup"]
        for it in ITEMS:
            poses += [f"above_{it}", f"at_{it}"]
        return poses

    def _run(self, coro):
        return self.loop.run_until_complete(coro)

    def _go(self, name: str):
        self._run(self.t.go_pose(self.arm, name))

    def pick(self, item: str) -> dict:
        try:
            self._run(self.t.release(self.arm))
            self._go(f"above_{item}")
            self._go(f"at_{item}")
            res = self._run(self.t.grasp(self.arm, self.torque_limit))
            self._go(f"above_{item}")
        except SystemExit as e:          # tactile.py reports setup problems via SystemExit
            return {"ok": False, "error": f"setup: {e}"}
        if res.state != "holding":
            return {"ok": False, "error": "gripper closed fully: nothing grasped", "gripper": "empty"}
        if not self.t.still_holding(self.arm, res.position):
            return {"ok": False, "error": "object slipped while lifting", "gripper": "empty"}
        self.grip_pos = res.position
        return {"ok": True, "gripper": "holding", "grip_opening": round(res.opening, 2)}

    def place_into(self, target: str) -> dict:
        if target == "tray":
            return {"ok": False, "error": "putting items back is not recorded on the real arm yet"}
        try:
            self._go("above_cup")
            if self.grip_pos is not None and not self.t.still_holding(self.arm, self.grip_pos):
                return {"ok": False, "error": "item was lost on the way to the cup", "gripper": "empty"}
            self._go("at_cup")
            self._run(self.t.release(self.arm))
            self._go("above_cup")
        except SystemExit as e:
            return {"ok": False, "error": f"setup: {e}"}
        self.grip_pos = None
        return {"ok": True, "released": "item", "at": target}

    def go_home(self) -> dict:
        try:
            self._go("home")
        except SystemExit as e:
            return {"ok": False, "error": f"setup: {e}"}
        return {"ok": True}

    def close(self):
        try:
            self._run(self.arm.freeze())
            self._run(self.arm.close())
        finally:
            self.loop.close()
