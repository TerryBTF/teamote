"""Space-bar episode recorder: SPACE starts an episode, SPACE ends it. No time limit, no "hold still 5 s".

Station records continuously in the background; this script only marks where each episode starts and
ends (Station frame pointers), saves them to ~/datasets/<name>/episodes.json as you go, and on quit
exports every episode with dataset-generator and merges them into ~/datasets/<name>.parquet (+ .mp4).

Keys:  SPACE start / end episode     x  discard the last finished episode     q  quit and export
       (Ctrl+C also quits and exports; already-finished episodes are never lost — they are in episodes.json)

Run with teleop already running in another terminal:
    cd ~/norma-core/software/station/examples/st3215-remote-teleop-py
    uv run --with pyarrow python ~/Documents/embodied-north-star-hackathon/scripts/record_episodes.py \
        --name pen_in_cup --task "put the pen into the cup"

Re-export later (e.g. different task text) without re-recording:
    ... record_episodes.py --name pen_in_cup --task "..." --export-only
"""

import argparse
import asyncio
import json
import logging
import os
import shutil
import subprocess
import sys
import termios
import time
import tty
from pathlib import Path

NORMA_CORE = Path(os.environ.get("NORMA_CORE", Path.home() / "norma-core"))
sys.path.insert(0, str(NORMA_CORE))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from software.station.shared.station_py import new_station_client  # noqa: E402
from target.gen_python.protobuf.drivers.st3215 import st3215  # noqa: E402
from episode_monitor import RecorderHealth, STATION_LOG  # noqa: E402

STATION_DIR = Path(os.environ.get("STATION_DIR", Path.home() / "tools/station"))
GREEN, YELLOW, RED, CYAN, BOLD, RESET = "\033[32m", "\033[33m", "\033[31m", "\033[36m", "\033[1m", "\033[0m"
logger = logging.getLogger("recorder")
logging.basicConfig(level=logging.WARNING)


def say(msg=""):
    # cbreak mode: emit \r\n ourselves
    sys.stdout.write("\r\033[K" + msg + "\r\n")
    sys.stdout.flush()


class Session:
    def __init__(self, path: Path, task: str):
        self.path = path
        self.data = json.loads(path.read_text()) if path.exists() else {"task": task, "episodes": []}
        self.data["task"] = task

    @property
    def episodes(self):
        return self.data["episodes"]

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=2))
        tmp.replace(self.path)


async def record(args, session: Session):
    client = await new_station_client(args.server, logger)
    ptr_q: asyncio.Queue = asyncio.Queue()
    st_q: asyncio.Queue = asyncio.Queue()
    client.follow("inference-states", ptr_q)
    client.follow("st3215/inference", st_q)

    state = {"ptr": None, "torque": False}

    async def pump_ptr():
        while True:
            e = await ptr_q.get()
            if e is None:
                return
            state["ptr"] = int.from_bytes(bytes(e.ID.ID), "little")

    async def pump_st():
        while True:
            e = await st_q.get()
            if e is None:
                return
            if st_q.qsize() > 50:          # keep only recent frames
                continue
            try:
                s = st3215.InferenceStateReader(e.Data)
            except Exception:
                continue
            for bus in s.get_buses() or []:
                info = bus.get_bus()
                if info and info.get_serial_number() == args.follower:
                    state["torque"] = any(
                        len(bytes(m.get_state())) > 0x28 and bytes(m.get_state())[0x28]
                        for m in bus.get_motors() or [])

    tasks = [asyncio.create_task(pump_ptr()), asyncio.create_task(pump_st())]
    keys: asyncio.Queue = asyncio.Queue()
    loop = asyncio.get_running_loop()
    loop.add_reader(sys.stdin.fileno(), lambda: keys.put_nowait(os.read(sys.stdin.fileno(), 1)))

    health = RecorderHealth(STATION_LOG)
    current = None  # dict(start=ptr, t0=monotonic)
    say(f"{BOLD}Recording '{args.name}'{RESET}  task: \"{session.data['task']}\"  "
        f"({len(session.episodes)} episodes already saved)")
    say("SPACE = start/end episode   x = discard last   q = quit & export")
    while state["ptr"] is None:
        await asyncio.sleep(0.05)

    last_alert = 0.0
    try:
        while True:
            try:
                k = await asyncio.wait_for(keys.get(), timeout=0.2)
            except asyncio.TimeoutError:
                k = None
            now = time.monotonic()
            if k == b" ":
                if current is None:
                    if not state["torque"]:
                        say(f"{RED}Follower torque is OFF (teleop not running) — nothing would be recorded.{RESET}")
                    else:
                        current = {"start": state["ptr"], "t0": now}
                        say(f"\a{GREEN}{BOLD}▶ EPISODE {len(session.episodes)} STARTED{RESET} at frame {current['start']}")
                else:
                    dur = now - current["t0"]
                    ep = {"start": current["start"], "end": state["ptr"], "seconds": round(dur, 1),
                          "wall_time": time.strftime("%H:%M:%S")}
                    session.episodes.append(ep)
                    session.save()
                    say(f"\a{CYAN}{BOLD}■ EPISODE {len(session.episodes) - 1} SAVED{RESET} "
                        f"{dur:.1f}s  frames {ep['start']}→{ep['end']}   (total {len(session.episodes)})")
                    current = None
            elif k in (b"x", b"X"):
                if current is not None:
                    say(f"{YELLOW}Episode in progress cancelled.{RESET}")
                    current = None
                elif session.episodes:
                    ep = session.episodes.pop()
                    session.save()
                    say(f"{YELLOW}Discarded last episode ({ep['seconds']}s). {len(session.episodes)} left.{RESET}")
            elif k in (b"q", b"Q"):
                if current is not None:
                    say(f"{YELLOW}Episode in progress not saved (press SPACE to end it first). Quitting.{RESET}")
                break

            health.poll()
            ok, htxt = health.status(state["torque"])
            if ok is False and now - last_alert > 5:
                last_alert = now
                say(f"\a{RED}{BOLD}!! {htxt}{RESET}")
            hcol = GREEN if ok else (RED + BOLD if ok is False else YELLOW)
            if current is None:
                head = f"{CYAN}READY{RESET} — SPACE to start episode {len(session.episodes)}"
            else:
                head = f"{GREEN}{BOLD}● REC ep {len(session.episodes)}  {now - current['t0']:5.1f}s{RESET} — SPACE to end"
            torque = "" if state["torque"] else f"  {RED}torque OFF{RESET}"
            sys.stdout.write(f"\r\033[K{head}{torque}  | {hcol}{htxt}{RESET}")
            sys.stdout.flush()
    finally:
        loop.remove_reader(sys.stdin.fileno())
        for t in tasks:
            t.cancel()


def drop_stale_goal_frames(table, pa):
    """Drop frames whose recorded goal lies outside the joint's calibrated range (stale servo goal register,
    e.g. goal=0 right after torque-on -> goal_norm ~21). Re-bases timestamps so the episode starts at 0."""
    joints = table["joints"].to_pylist()
    bad = [any(not (j["range_min"] - 50 <= j["goal"] <= j["range_max"] + 50) for j in r) for r in joints]
    if not any(bad):
        return table
    kept = table.filter(pa.array([not b for b in bad]))
    ts = kept["timestamp_ns_since_episode_start"].to_pylist()
    if ts:
        idx = kept.schema.get_field_index("timestamp_ns_since_episode_start")
        kept = kept.set_column(idx, kept.schema.field(idx), pa.array([x - ts[0] for x in ts], type=pa.uint64()))
    say(f"  {YELLOW}dropped {sum(bad)} frames with an out-of-range goal (stale goal register){RESET}")
    return kept


def export(args, session: Session):
    eps = session.episodes
    if not eps:
        say("No episodes to export.")
        return
    out_dir = Path(args.out).expanduser()
    work = out_dir / args.name
    parts = []
    say(f"\r\nExporting {len(eps)} episodes, task \"{session.data['task']}\" ...")
    for i, ep in enumerate(eps):
        prefix = work / f"ep_{i:03d}"
        if prefix.exists():
            shutil.rmtree(prefix)
        merged = prefix.with_suffix(".parquet")
        merged.unlink(missing_ok=True)
        # Huge duration => dataset-generator never auto-splits; the episode ends at our -to pointer.
        cmd = [str(STATION_DIR / "dataset-generator"), "-no-tui",
               "-episode.duration", "100000", "-episode.min-commands", str(args.min_commands),
               "-from", str(ep["start"]), "-to", str(ep["end"]), "-robot", args.server,
               # replay-recorded episodes carry their own task (from the source dataset)
               "-output", str(prefix), "-task", ep.get("task") or session.data["task"]]
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=STATION_DIR)
        if merged.exists():
            parts.append(merged)
            say(f"  ep {i}: ok ({ep['seconds']}s)")
        else:
            reason = [l for l in (r.stdout + r.stderr).splitlines() if "discarded" in l or "ERR" in l]
            say(f"  {RED}ep {i}: NOT exported{RESET} {reason[-1] if reason else '(no frames recorded in that range)'}")
    if not parts:
        say(f"{RED}Nothing exported.{RESET}")
        return
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError:
        say(f"{RED}pyarrow missing — run with: uv run --with pyarrow python ... --export-only{RESET}")
        return
    tables = [drop_stale_goal_frames(pq.read_table(p), pa) for p in parts]
    final = out_dir / f"{args.name}.parquet"
    pq.write_table(pa.concat_tables(tables), final)
    n = sum(t.num_rows for t in tables)
    say(f"{GREEN}{BOLD}Saved {final}{RESET}: {len(parts)}/{len(eps)} episodes, {n} frames")
    if not args.no_video:
        mp4 = final.with_suffix(".mp4")
        subprocess.run([str(STATION_DIR / "dataset-mp4"), "--input", str(final), "--output", str(mp4)],
                       capture_output=True, cwd=STATION_DIR)
        if mp4.exists():
            say(f"Preview video: {mp4}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True, help="dataset name -> ~/datasets/<name>.parquet")
    p.add_argument("--task", required=True, help="natural-language task description stored with every frame")
    p.add_argument("--out", default="~/datasets")
    p.add_argument("--server", default="localhost")
    p.add_argument("--follower", default="5B61034577")
    p.add_argument("--min-commands", type=int, default=1,
                   help="dataset-generator drops episodes with fewer goal changes than this")
    p.add_argument("--export-only", action="store_true", help="skip recording, just (re-)export episodes.json")
    p.add_argument("--no-video", action="store_true")
    args = p.parse_args()

    session = Session(Path(args.out).expanduser() / args.name / "episodes.json", args.task)
    if not args.export_only:
        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        try:
            tty.setcbreak(fd)
            asyncio.run(record(args, session))
        except KeyboardInterrupt:
            pass
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)
            print()
        session.save()
    export(args, session)
    os._exit(0)


if __name__ == "__main__":
    main()
