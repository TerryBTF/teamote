"""Per-joint leader/follower alignment snapshot, using the teleop example's own mapping.

For each motor: leader % of its calibrated arc, the follower goal teleop would command for it,
the follower's actual position, and the error (steps and degrees). Also shows current and whether
the follower is likely being held by the over-current protection.

    cd ~/norma-core/software/station/examples/st3215-remote-teleop-py
    uv run python ~/Documents/embodied-north-star-hackathon/scripts/teleop_align.py [--watch]
"""

import argparse
import asyncio
import logging
import os
import sys
from pathlib import Path

NORMA_CORE = Path(os.environ.get("NORMA_CORE", Path.home() / "norma-core"))
TELEOP_DIR = NORMA_CORE / "software/station/examples/st3215-remote-teleop-py"
sys.path.insert(0, str(NORMA_CORE))
sys.path.insert(0, str(TELEOP_DIR))

from software.station.shared.station_py import new_station_client  # noqa: E402
from target.gen_python.protobuf.drivers.st3215 import st3215  # noqa: E402
from config import MotorConfig  # noqa: E402
from mirror import get_steps_range, normalize_position, shortest_distance  # noqa: E402
from state import find_bus, parse_motor_state  # noqa: E402

DEG_PER_STEP = 360 / 4096
logger = logging.getLogger("align")


def snapshot(state, leader_serial, follower_serial, cfg):
    lb, fb = find_bus(state, leader_serial), find_bus(state, follower_serial)
    if lb is None or fb is None:
        return "leader or follower bus missing"
    leaders = {m.get_id(): parse_motor_state(m) for m in lb.get_motors() or []}
    followers = {m.get_id(): parse_motor_state(m) for m in fb.get_motors() or []}
    rows = [f"{'J':>3} {'leader%':>8} {'follow%':>8} {'goal':>5} {'pos':>5} {'err':>5} {'err°':>6} {'cur':>4}  note"]
    worst = 0.0
    for mid in sorted(followers):
        L, F = leaders.get(mid), followers[mid]
        if L is None:
            continue
        lp = normalize_position(L.present_position, L.range_min, L.range_max, cfg)
        fp = normalize_position(F.present_position, F.range_min, F.range_max, cfg)
        usable = get_steps_range(F.range_min, F.range_max, cfg) - 2 * cfg.safety_margin
        goal = (F.range_min + int(lp / 100.0 * usable) + cfg.safety_margin) % cfg.max_steps
        err = shortest_distance(goal, F.present_position, cfg)
        deg = err * DEG_PER_STEP
        worst = max(worst, deg)
        notes = []
        thr = cfg.get_current_threshold(mid)
        if thr and F.current >= thr:
            notes.append("OVER-CURRENT hold")
        if err <= cfg.deadband:
            notes.append("within deadband")
        elif deg > 5:
            notes.append("<-- off")
        rows.append(f"M{mid:<2} {lp:7.1f}% {fp:7.1f}% {goal:5d} {F.present_position:5d} {err:5d} {deg:5.1f}° {F.current:4d}  {', '.join(notes)}")
    rows.append(f"worst joint error: {worst:.1f}°  (deadband = {cfg.deadband} steps = {cfg.deadband * DEG_PER_STEP:.1f}°)")
    return "\n".join(rows)


async def main(args):
    cfg = MotorConfig()
    client = await new_station_client(args.server, logger)
    q: asyncio.Queue = asyncio.Queue()
    client.follow("st3215/inference", q)
    while True:
        entry = await q.get()
        # drain to newest
        while not q.empty():
            entry = q.get_nowait()
        out = snapshot(st3215.InferenceStateReader(entry.Data), args.leader, args.follower, cfg)
        if not args.watch:
            print(out, flush=True)
            os._exit(0)
        sys.stdout.write("\033[H\033[J" + out + "\n")
        sys.stdout.flush()
        await asyncio.sleep(0.3)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--server", default="localhost")
    p.add_argument("--leader", default="5B61034821")
    p.add_argument("--follower", default="5B61034577")
    p.add_argument("--watch", action="store_true", help="refresh continuously")
    try:
        asyncio.run(main(p.parse_args()))
    except KeyboardInterrupt:
        pass
