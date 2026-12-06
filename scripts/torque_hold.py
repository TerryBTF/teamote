"""Turn follower torque on without motion (goal := present position first), or off.

Station publishes inference/normvla frames only while some follower motor has torque, so a
limp arm (after calibration freeze, teleop exit or a policy stop) gives "no new inference frames".
With torque off the goal register holds stale values; enabling torque would jump the arm there.
This script writes goal = present for M1-M8, reads it back, and only then enables torque.

    python scripts/torque_hold.py          # hold the current pose
    python scripts/torque_hold.py --off    # release (the arm goes limp: support it)
"""
import argparse
import asyncio
import logging
import os
from pathlib import Path
import sys

repo = Path(os.environ.get("NORMA_CORE", "~/norma-core")).expanduser()
sys.path[:0] = [str(repo), str(repo / "software/station/shared")]
from station_py import new_station_client, send_commands  # noqa: E402
from target.gen_python.protobuf.drivers.st3215 import st3215  # noqa: E402
from target.gen_python.protobuf.station import commands, drivers  # noqa: E402

BUS = "5B61034577"
TORQUE, GOAL, POSITION = 0x28, 0x2A, 0x38


def word(b, addr):
    return int.from_bytes(b[addr:addr + 2], "little")


async def motors(client, bus):
    e = await asyncio.wait_for(client.read_from_tail("st3215/inference", b"\x01", 1, 1, 1).data.get(), 3)
    for b in st3215.InferenceStateReader(e.Data).get_buses() or []:
        if b.get_bus() and b.get_bus().get_serial_number() == bus:
            ms = {m.get_id(): bytes(m.get_state()) for m in b.get_motors() or []}
            if sorted(ms) != list(range(1, 9)):
                raise SystemExit(f"Follower reports motors {sorted(ms)}, expected 1..8")
            return ms
    raise SystemExit(f"Follower {bus} not found")


def sync_write(bus, address, values):
    writes = [st3215.ST3215SyncWriteCommand_MotorWrite(motor_id=m, value=v) for m, v in values.items()]
    body = st3215.Command(target_bus_serial=bus,
                          sync_write=st3215.ST3215SyncWriteCommand(address=address, motors=writes)).encode()
    return commands.DriverCommand(type=drivers.StationCommandType.STC_ST3215_COMMAND, body=body)


async def main(args):
    client = await new_station_client(args.server, logging.getLogger("torque_hold"))
    if args.off:
        await send_commands(client, [sync_write(args.bus, TORQUE, {m: b"\x00" for m in range(1, 9)})])
        print("Torque off on M1-M8.")
        return
    await hold(client, args.bus, args.tolerance)


async def hold(client, bus, tolerance=20, verbose=True):
    """Enable torque on M1-M8 at the current pose: goal := present, verify, then torque on."""
    state = await motors(client, bus)
    negative = [m for m, s in state.items() if word(s, POSITION) & 0x8000]
    if negative:
        raise SystemExit(f"Negative present position on {negative}; check calibration before holding")
    present = {m: word(s, POSITION) for m, s in state.items()}
    await send_commands(client, [sync_write(bus, GOAL, {m: p.to_bytes(2, "little") for m, p in present.items()})])
    await asyncio.sleep(0.5)
    state = await motors(client, bus)
    for m, s in state.items():
        goal, now = word(s, GOAL), word(s, POSITION) & 0x7FFF
        if verbose:
            print(f"M{m}: present={now} goal={goal} torque={s[TORQUE]}")
        if abs(goal - now) > tolerance:
            raise SystemExit(f"M{m}: goal {goal} differs from present {now}; torque NOT enabled")
    await send_commands(client, [sync_write(bus, TORQUE, {m: b"\x01" for m in range(1, 9)})])
    await asyncio.sleep(0.5)
    state = await motors(client, bus)
    print("Torque now:", [state[m][TORQUE] for m in range(1, 9)], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--server", default="localhost:8888")
    p.add_argument("--bus", default=BUS)
    p.add_argument("--off", action="store_true")
    p.add_argument("--tolerance", type=int, default=20, help="max goal/present mismatch (ticks) before enabling")
    asyncio.run(main(p.parse_args()))
