"""Move the follower slowly to the training start pose (median first frame of a LeRobot dataset).

Each joint moves at most --max-step ticks per 50 ms along the short way round, all joints arriving
together. Torque must already be on (scripts/torque_hold.py). Ctrl-C stops at the current waypoint.

    python scripts/move_home.py                 # print the plan only
    python scripts/move_home.py --execute
"""
import argparse
import asyncio
import glob
import logging
import os
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq

repo = Path(os.environ.get("NORMA_CORE", "~/norma-core")).expanduser()
sys.path[:0] = [str(repo), str(repo / "software/station/shared"), str(Path(__file__).parent)]
from station_py import new_station_client, send_commands  # noqa: E402
from torque_hold import BUS, GOAL, POSITION, TORQUE, motors, sync_write, word  # noqa: E402
from calibration_sync import live_state  # noqa: E402

DATASET = Path(__file__).resolve().parent.parent / "data/Hackthon-OOD-left-right"


def start_pose(root):
    files = sorted(glob.glob(str(root / "data/chunk-*/*.parquet")))
    if not files:
        raise SystemExit(f"No episodes under {root}")
    starts = [pq.read_table(f, columns=["observation.state"]).slice(0, 1).to_pylist()[0]["observation.state"] for f in files]
    return np.median(np.array(starts), axis=0)


async def main(args):
    client = await new_station_client(args.server, logging.getLogger("move_home"))
    await go_home(client, args.bus, args.dataset, args.max_step, args.execute)


async def go_home(client, bus, dataset=DATASET, max_step=15, execute=True, tolerance=40):
    """Move slowly to the dataset's median start pose; raise if it is not reached within tolerance."""
    home = start_pose(dataset)
    live = await live_state(client, bus)
    state = await motors(client, bus)
    if not all(state[m][TORQUE] for m in range(1, 9)):
        raise SystemExit("Torque is off on some motors; run scripts/torque_hold.py first")
    current, target = [], []
    for m in range(1, 9):
        lo, hi = live[m]["arc"]
        span = (hi - lo) % 4096
        current.append(word(state[m], POSITION))
        target.append(round(lo + float(np.clip(home[m - 1], 0, 1)) * span) % 4096)
    diff = [((t - c + 2048) % 4096) - 2048 for c, t in zip(current, target)]
    n = max(1, int(np.ceil(max(abs(d) for d in diff) / max_step)))
    print("current:", current)
    print("home   :", target, f"(normalized {home.round(3).tolist()})")
    print(f"largest move {max(abs(d) for d in diff)} ticks -> {n} waypoints, about {n * 0.05:.1f} s")
    if not execute:
        print("Plan only. Add --execute to move (workspace clear).")
        return
    for k in range(1, n + 1):
        goal = {m: (round(current[m - 1] + diff[m - 1] * k / n) % 4096).to_bytes(2, "little") for m in range(1, 9)}
        await send_commands(client, [sync_write(bus, GOAL, goal)])
        await asyncio.sleep(0.05)
    await asyncio.sleep(1.0)
    state = await motors(client, bus)
    final = [word(state[m], POSITION) for m in range(1, 9)]
    err = [abs(((f - t + 2048) % 4096) - 2048) for f, t in zip(final, target)]
    print("reached:", final, "error:", err, flush=True)
    far = [f"M{m}={e}" for m, e in enumerate(err[:7], start=1) if e > tolerance]
    if far:
        raise RuntimeError(f"Home pose not reached ({', '.join(far)} ticks off); check for obstruction")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--server", default="localhost:8888")
    p.add_argument("--bus", default=BUS)
    p.add_argument("--dataset", type=Path, default=DATASET)
    p.add_argument("--max-step", type=int, default=15, help="max ticks per joint per 50 ms")
    p.add_argument("--execute", action="store_true")
    asyncio.run(main(p.parse_args()))
