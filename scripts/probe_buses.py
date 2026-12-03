"""Print every ST3215 bus on a running Station: serial, motors, voltage, position, temp, status.

Use it to tell leader (5-7.4 V rail) from follower (12 V rail) and to sanity-check wiring.
Run with the teleop example's env (has the generated protobufs):

    cd ~/norma-core/software/station/examples/st3215-remote-teleop-py
    uv run python ~/Documents/embodied-north-star-hackathon/scripts/probe_buses.py [--server localhost]
"""

import argparse
import asyncio
import logging
import os
import sys
from pathlib import Path

NORMA_CORE = Path(os.environ.get("NORMA_CORE", Path.home() / "norma-core"))
sys.path.insert(0, str(NORMA_CORE))

from software.station.shared.station_py import new_station_client  # noqa: E402
from target.gen_python.protobuf.drivers.st3215 import st3215  # noqa: E402

RAM_TORQUE_ENABLE = 0x28
RAM_PRESENT_POSITION = 0x38
RAM_PRESENT_VOLTAGE = 0x3E  # 0.1 V units
RAM_PRESENT_TEMP = 0x3F
RAM_STATUS = 0x40

logger = logging.getLogger("probe")


def _u8(b: bytes, a: int) -> int:
    return b[a] if len(b) > a else 0


def _u16(b: bytes, a: int) -> int:
    return int.from_bytes(b[a:a + 2], "little") if len(b) >= a + 2 else 0


async def main(server: str) -> None:
    client = await new_station_client(server, logger)
    q: asyncio.Queue = asyncio.Queue()
    client.follow("st3215/inference", q)
    entry = await asyncio.wait_for(q.get(), timeout=10)
    state = st3215.InferenceStateReader(entry.Data)

    for bus in state.get_buses() or []:
        info = bus.get_bus()
        motors = bus.get_motors() or []
        volts = []
        print(f"\n== bus {info.get_serial_number() if info else '?'}  motors={len(motors)}")
        for m in motors:
            s = bytes(m.get_state())
            v = _u8(s, RAM_PRESENT_VOLTAGE) / 10
            volts.append(v)
            print(f"  M{m.get_id()}  pos={_u16(s, RAM_PRESENT_POSITION) & 0x0FFF:4d}  {v:4.1f}V  "
                  f"{_u8(s, RAM_PRESENT_TEMP)}C  torque={_u8(s, RAM_TORQUE_ENABLE)}  status=0x{_u8(s, RAM_STATUS):02x}  "
                  f"range=[{m.get_range_min()},{m.get_range_max()}]")
        if volts:
            avg = sum(volts) / len(volts)
            role = "FOLLOWER (12 V)" if avg > 10 else "LEADER (low-voltage)"
            print(f"  -> avg {avg:.1f} V  => likely {role}")
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--server", default="localhost")
    asyncio.run(main(p.parse_args().server))
