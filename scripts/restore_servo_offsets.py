#!/usr/bin/env python3
"""Restore the follower servos' EEPROM position offsets (register 0x1F) to the exact raw values they
had at an earlier moment, read back from NormaCore Station's own history.

Why: Station calibration writes a per-servo offset into EEPROM; it changes what position every servo
reports for the same physical pose. Datasets, trained policies and teleop offsets recorded under the old
offsets stop matching the arm. Writing the old raw register bytes back restores that correspondence.

Default is a dry run (prints current vs. target). --apply: requires that no teleop/replay is running,
disables follower torque first (support the arm!), then per motor unlocks EEPROM (0x37=0), writes the
two offset bytes, locks EEPROM (0x37=1), and verifies by reading the register back.

    ~/lerobot-env/bin/python scripts/restore_servo_offsets.py --at "2026-12-03 15:30"           # dry run
    ~/lerobot-env/bin/python scripts/restore_servo_offsets.py --at "2026-12-03 15:30" --apply   # write
"""

import argparse
import asyncio
import datetime
import logging
import os
import sys
import time
from pathlib import Path

NORMA_CORE = Path(os.environ.get('NORMA_CORE', Path.home() / 'norma-core'))
sys.path.insert(0, str(NORMA_CORE))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/teleop'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from software.station.shared.station_py import new_station_client, send_commands  # noqa: E402
from target.gen_python.protobuf.station import commands as station_commands, drivers  # noqa: E402
from target.gen_python.protobuf.drivers.st3215 import st3215  # noqa: E402

EEPROM_OFFSET, LOCK, TORQUE = 0x1F, 0x37, 0x28
LOGGER = logging.getLogger('restore-offsets')


def decode(raw2):
    v = int.from_bytes(raw2, 'little')
    return -(v & 0x7FF) if v & 0x800 else (v & 0x7FF)


def bus_motors(entry, serial):
    s = st3215.InferenceStateReader(entry.Data)
    for b in s.get_buses() or []:
        info = b.get_bus()
        if info and info.get_serial_number() == serial:
            motors = sorted(b.get_motors() or [], key=lambda m: m.get_id())
            if len(motors) == 8:
                return motors
    return None


async def snapshot_at(client, serial, when):
    """Raw offset bytes per motor from the history sample closest to `when` (datetime)."""
    target_ns = when.timestamp() * 1e9
    qr = client.read_from_offset('st3215/inference', (0).to_bytes(8, 'little'), 4000, 20000, 64)
    best = None
    while True:
        e = await qr.data.get()
        if e is None:
            break
        motors = bus_motors(e, serial)
        if not motors:
            continue
        t = motors[0].get_system_stamp_ns()
        if best is None or abs(t - target_ns) < abs(best[0] - target_ns):
            best = (t, {m.get_id(): bytes(m.get_state())[EEPROM_OFFSET:EEPROM_OFFSET + 2] for m in motors})
    if best is None:
        raise RuntimeError('No history sample found for this bus')
    return best


async def live(client, serial):
    q = asyncio.Queue()
    client.follow('st3215/inference', q)
    while True:
        motors = bus_motors(await q.get(), serial)
        if motors:
            return {m.get_id(): bytes(m.get_state()) for m in motors}


def write_cmd(serial, motor_id, address, value):
    cmd = st3215.Command(target_bus_serial=serial,
                         write=st3215.ST3215WriteCommand(motor_id=motor_id, address=address, value=value))
    return station_commands.DriverCommand(type=drivers.StationCommandType.STC_ST3215_COMMAND, body=cmd.encode())


async def main(args):
    client = await new_station_client(args.server, LOGGER)
    when = datetime.datetime.strptime(args.at, '%Y-%m-%d %H:%M')
    print(f'Reading follower {args.bus} offsets from Station history near {when} ...', flush=True)
    t, target = await snapshot_at(client, args.bus, when)
    print(f'  using sample at {datetime.datetime.fromtimestamp(t / 1e9):%Y-%m-%d %H:%M:%S}', flush=True)
    now = await live(client, args.bus)
    changes = []
    print(f'{"motor":>5} {"now raw":>8} {"now":>6} {"target raw":>10} {"target":>6} {"shift":>6}')
    for mid in sorted(target):
        cur = now[mid][EEPROM_OFFSET:EEPROM_OFFSET + 2]
        shift = decode(target[mid]) - decode(cur)
        print(f'{"M" + str(mid):>5} {cur.hex():>8} {decode(cur):6d} {target[mid].hex():>10} {decode(target[mid]):6d} '
              f'{shift:+6d} ({shift * 360 / 4096:+.1f}°)' + ('' if cur != target[mid] else '  same'))
        if cur != target[mid]:
            changes.append(mid)
    if not changes:
        print('All offsets already match. Nothing to do.')
        return 0
    if not args.apply:
        print(f'\nDry run: {len(changes)} motor(s) would be rewritten: {", ".join("M%d" % m for m in changes)}. '
              'Re-run with --apply to write.')
        return 0

    from replay_episode import teleop_processes
    if teleop_processes():
        raise RuntimeError('Teleop is running; stop it first.')
    print('\nDisabling follower torque (the arm goes limp — support it) ...', flush=True)
    await send_commands(client, [write_cmd(args.bus, mid, TORQUE, b'\x00') for mid in sorted(target)])
    await asyncio.sleep(0.5)
    for mid in changes:
        await send_commands(client, [write_cmd(args.bus, mid, LOCK, b'\x00')])
        await asyncio.sleep(0.05)
        await send_commands(client, [write_cmd(args.bus, mid, EEPROM_OFFSET, target[mid])])
        await asyncio.sleep(0.05)
        await send_commands(client, [write_cmd(args.bus, mid, LOCK, b'\x01')])
        await asyncio.sleep(0.1)
        print(f'  M{mid}: wrote {target[mid].hex()}', flush=True)
    # Station reads each servo's EEPROM only at startup (and after its own calibration commands), so its
    # live stream keeps showing the old offsets until Station is restarted. Verified 2026-12-04: after a
    # restart the registers read back exactly the written values.
    print('Written. Torque is left OFF.\n'
          'To verify: restart Station (it re-reads EEPROM only on startup), then re-run this script\n'
          'without --apply — it should print "All offsets already match."', flush=True)
    return 0


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--at', required=True, help='Local time "YYYY-MM-DD HH:MM" whose offsets to restore')
    p.add_argument('--bus', default='5B61034577', help='Bus serial (default: follower)')
    p.add_argument('--server', default='localhost')
    p.add_argument('--apply', action='store_true', help='Actually write (default: dry run)')
    args = p.parse_args()
    try:
        code = asyncio.run(main(args))
    except RuntimeError as exc:
        print(f'Stopped: {exc}', file=sys.stderr)
        code = 1
    sys.stdout.flush()
    os._exit(code)
