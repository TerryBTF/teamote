"""Read and restore an ST3215 follower calibration so several Station computers agree.

A Station calibration lives in two places:
  * each motor's EEPROM Offset register (0x1F, int16), which shifts the reported ticks;
  * Station's frozen arc per motor (centered on 2048), stored in its st3215/meta queue.
Recordings carry the arcs in every frame but not the offsets.

Subcommands
  scan DIR     Offline: scan a copied Station st3215/ directory (WAL files only) and print, per motor,
               every Offset value seen with its time window, plus the frozen arcs in meta.
  history      Online: read a running Station's st3215/rx history (WAL and store) and print the same.
  live         Online: print the follower's current offsets and arcs.
  restore      Online: freeze the given arcs and offsets in one FreezeCalibrationCommand
               (--calibration configs/follower_calibration_2026-12-03.json).
               Dry run unless --apply. Hold the arm and stop teleop/policies first.
"""
import argparse
import asyncio
from collections import defaultdict
import datetime as dt
import logging
import os
from pathlib import Path
import re
import sys

repo = Path(os.environ.get("NORMA_CORE", "~/norma-core")).expanduser()
sys.path[:0] = [str(repo), str(repo / "software/station/shared")]

BUS = "5B61034577"
OFFSET, POSITION = 0x1F, 0x38


def int16(b):
    v = int.from_bytes(b, "little")
    return v - 0x10000 if v & 0x8000 else v


def tick(b):
    v = int.from_bytes(b, "little")
    return (-(v & 0x7FFF) if v & 0x8000 else v) & 4095


def when(ns):
    return dt.datetime.fromtimestamp(ns / 1e9).strftime("%m-%d %H:%M:%S") if ns else "?"


def print_runs(samples):
    """samples: motor -> [(stamp_ns, offset)] ; prints contiguous runs of equal offset."""
    for motor in sorted(samples):
        runs = []
        for stamp, off in sorted(samples[motor]):
            if not runs or runs[-1][1] != off:
                runs.append([stamp, off, stamp, 0])
            runs[-1][2] = stamp
            runs[-1][3] += 1
        # Single samples between runs are writes in progress; hide them.
        shown = [r for r in runs if r[3] > 1] or runs
        print(f"M{motor}: " + " | ".join(f"{when(a)} .. {when(b)[6:]} offset={o:+d} (n={n})" for a, o, b, n in shown))


# ---------- offline WAL scan ----------

def varint(b, i):
    v = s = 0
    while True:
        c = b[i]
        v |= (c & 0x7F) << s
        i += 1
        s += 7
        if not c & 0x80:
            return v, i


def scan_wal(path, serial):
    """Heuristic scan of a normfs WAL for RxEnvelope motor snapshots (field 12 motor_id, field 20 data)."""
    d = path.read_bytes()
    out = defaultdict(list)
    for m in re.finditer(rb"\x60([\x01-\x08])\xa2\x01", d):
        n, i = varint(d, m.end())
        data = d[i:i + n]
        head = d[max(0, m.start() - 160):m.start()]
        if n <= POSITION + 2 or serial.encode() not in head:
            continue
        stamp = None
        for k in (x.start() for x in re.finditer(rb"\x10[\x80-\xff]{8}[\x00-\x7f]", head)):
            v, _ = varint(head, k + 1)
            if 1.7e18 < v < 1.9e18:
                stamp = v
        out[m.group(1)[0]].append((stamp or 0, int16(data[OFFSET:OFFSET + 2])))
    return out


def scan_meta_wal(path, serial):
    """Frozen arcs: MetaEnvelope type 2 with repeated MotorArc (field 10)."""
    from target.gen_python.protobuf.drivers.st3215 import st3215
    d = path.read_bytes()
    found = []
    for m in re.finditer(rb"\x20\x02", d):
        for end in range(min(len(d), m.start() + 400), m.start() + 20, -1):  # longest decode wins
            try:
                env = st3215.MetaEnvelopeReader(memoryview(d[m.start():end]))
                arcs = env.get_arcs() or []
                if (env.get_bus_serial() == serial and len(arcs) == 8
                        and sorted(a.get_motor_id() for a in arcs) == list(range(1, 9))):
                    found.append({a.get_motor_id(): (a.get_min_angle(), a.get_max_angle()) for a in arcs})
                    break
            except Exception:
                continue
    return found


def cmd_scan(args):
    root = Path(args.dir).expanduser()
    samples = defaultdict(list)
    wals = sorted((root / "rx" / "wal").glob("*.wal"))
    for w in wals:
        for motor, s in scan_wal(w, args.bus).items():
            samples[motor] += s
    stores = sorted((root / "rx" / "store").glob("*.store"))
    print(f"rx WAL files: {[w.name for w in wals]}; store files not readable offline: {len(stores)}")
    print_runs(samples)
    for w in sorted((root / "meta" / "wal").glob("*.wal")):
        for arcs in scan_meta_wal(w, args.bus):
            print("frozen arcs in meta:", [arcs[i] for i in range(1, 9)])


# ---------- online ----------

async def connect(server):
    from station_py import new_station_client
    return await new_station_client(server, logging.getLogger("calibration_sync"))


async def live_state(client, bus):
    from target.gen_python.protobuf.drivers.st3215 import st3215
    stream = client.read_from_tail("st3215/inference", b"\x01", 1, 1, 1)
    entry = await asyncio.wait_for(stream.data.get(), 3)
    if entry is None:
        raise SystemExit(f"No st3215/inference data: {stream.err}")
    for b in st3215.InferenceStateReader(entry.Data).get_buses() or []:
        if b.get_bus() and b.get_bus().get_serial_number() == bus:
            motors = sorted(b.get_motors() or [], key=lambda m: m.get_id())
            return {m.get_id(): dict(offset=int16(bytes(m.get_state())[OFFSET:OFFSET + 2]),
                                     tick=tick(bytes(m.get_state())[POSITION:POSITION + 2]),
                                     arc=(m.get_range_min(), m.get_range_max()),
                                     frozen=m.get_range_freezed()) for m in motors}
    raise SystemExit(f"Follower {bus} not found in st3215/inference")


async def cmd_live(args):
    client = await connect(args.server)
    for mid, s in (await live_state(client, args.bus)).items():
        print(f"M{mid}: offset={s['offset']:+5d} tick={s['tick']:4d} arc={s['arc']} frozen={s['frozen']}")


async def cmd_history(args):
    from target.gen_python.protobuf.drivers.st3215 import st3215
    client = await connect(args.server)
    stream = client.read_from_offset("st3215/rx", b"\x00", 0, args.step, 256)
    samples = defaultdict(list)
    count = 0
    while True:
        entry = await asyncio.wait_for(stream.data.get(), 30)
        if entry is None:
            break
        count += 1
        try:
            env = st3215.RxEnvelopeReader(memoryview(bytes(entry.Data)))
            data = bytes(env.get_data() or b"")
            if env.get_bus() and env.get_bus().get_serial_number() == args.bus and len(data) > POSITION + 2:
                samples[env.get_motor_id()].append((env.get_local_stamp_ns(), int16(data[OFFSET:OFFSET + 2])))
        except Exception:
            continue
    print(f"read {count} rx entries (every {args.step}th)")
    print_runs(samples)


def recorded_arcs(path):
    sys.path.insert(0, str(Path(__file__).parent))
    from raw_station_frame import recorded_ranges
    return dict(enumerate(recorded_ranges(path), start=1))


async def cmd_restore(args):
    from station_py import send_commands
    from target.gen_python.protobuf.drivers.st3215 import st3215
    from target.gen_python.protobuf.station import commands, drivers
    if args.calibration:
        import json
        cal = json.loads(args.calibration.read_text())
        if cal["bus_serial"] != args.bus:
            raise SystemExit(f"{args.calibration} is for bus {cal['bus_serial']}, not {args.bus}")
        motors = cal["motors"]
        arcs = {m: (motors[str(m)]["range_min"], motors[str(m)]["range_max"]) for m in range(1, 9)}
        args.offsets = [motors[str(m)]["offset_i16"] for m in range(1, 9)]
        for m in range(1, 9):
            fa = motors[str(m)]["freeze_arc"]
            if (fa["min_angle"], fa["max_angle"], fa["midpoint"]) != (*arcs[m], (args.offsets[m - 1] + 2048) % 4096):
                raise SystemExit(f"M{m}: freeze_arc disagrees with range/offset in {args.calibration}")
    elif args.arcs_from and args.offsets:
        arcs = recorded_arcs(args.arcs_from)
    else:
        raise SystemExit("restore needs --calibration FILE, or --arcs-from RECORDING with --offsets")
    if len(args.offsets) != 8:
        raise SystemExit("--offsets needs eight values M1..M8")
    plan = []
    for mid in range(1, 9):
        lo, hi = arcs[mid]
        if (lo + (hi - lo) % 4096 // 2) % 4096 != 2048:
            raise SystemExit(f"M{mid} arc {lo}..{hi} is not centered on 2048; not a Station frozen arc")
        off = args.offsets[mid - 1]
        if not -2047 <= off <= 2047:
            raise SystemExit(f"M{mid} offset {off} outside -2047..2047")
        midpoint = (off + 2048) % 4096
        if midpoint == 0:
            raise SystemExit(f"M{mid}: midpoint 0 means 'not provided' to Station; cannot restore offset {off}")
        plan.append(st3215.FreezeMotorArc(motor_id=mid, min_angle=lo, max_angle=hi, midpoint=midpoint))
    client = await connect(args.server)
    before = await live_state(client, args.bus)
    print("motor  offset now -> target   arc now -> target")
    for a, off in zip(plan, args.offsets):
        s = before[a.motor_id]
        print(f"M{a.motor_id}    {s['offset']:+5d} -> {off:+5d}   {s['arc']} -> {(a.min_angle, a.max_angle)}")
    if not args.apply:
        print("Dry run. Add --apply to write (hold the arm; teleop and policies stopped).")
        return
    body = st3215.Command(target_bus_serial=args.bus,
                          freeze_calibration=st3215.FreezeCalibrationCommand(freeze=True, arcs=plan)).encode()
    await send_commands(client, [commands.DriverCommand(type=drivers.StationCommandType.STC_ST3215_COMMAND, body=body)])
    await asyncio.sleep(args.settle)
    after = await live_state(client, args.bus)
    bad = [f"M{a.motor_id}: offset {after[a.motor_id]['offset']} arc {after[a.motor_id]['arc']}"
           for a, off in zip(plan, args.offsets)
           if after[a.motor_id]["offset"] != off or after[a.motor_id]["arc"] != (a.min_angle, a.max_angle)]
    if bad:
        raise SystemExit("Verification failed: " + "; ".join(bad))
    print("Restored and verified: offsets and arcs match on all eight motors.")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bus", default=BUS)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scan")
    s.add_argument("dir", help="copied station_data/<hash>/st3215 directory")
    for name in ("live", "history", "restore"):
        q = sub.add_parser(name)
        q.add_argument("--server", default="localhost:8888")
        if name == "history":
            q.add_argument("--step", type=int, default=200, help="read every Nth rx entry")
        if name == "restore":
            q.add_argument("--calibration", type=Path, help="calibration JSON, e.g. configs/follower_calibration_2026-12-03.json")
            q.add_argument("--arcs-from", type=Path, help="NormaCore recording .parquet (with --offsets)")
            q.add_argument("--offsets", type=int, nargs="+", metavar="OFF")
            q.add_argument("--apply", action="store_true")
            q.add_argument("--settle", type=float, default=5.0)
    args = p.parse_args()
    if args.cmd == "scan":
        cmd_scan(args)
    else:
        asyncio.run({"live": cmd_live, "history": cmd_history, "restore": cmd_restore}[args.cmd](args))


if __name__ == "__main__":
    main()
