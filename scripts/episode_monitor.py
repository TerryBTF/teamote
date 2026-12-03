"""Live episode monitor: mirrors dataset-generator's episode-splitting rule while you record.

dataset-generator (norma-core/software/station/bin/dataset-generator/internal/episodes.go) splits episodes offline:
  * START: first frame where any follower goal position changes (teleop sent a new command).
  * END:   elapsed >= -episode.duration  AND  >= 5 s since the last goal change (5 s is hard-coded).
           Stopping early does NOT end the episode: if you go still before `duration` and then move again,
           it is the SAME episode.
  * DISCARD: < -episode.min-commands goal changes (default 100), or a > 500 ms gap between frames.

This script applies the same rule live to the follower bus so you can see where you are.
Run (with teleop already running in another terminal):

    cd ~/norma-core/software/station/examples/st3215-remote-teleop-py
    uv run python ~/Documents/embodied-north-star-hackathon/scripts/episode_monitor.py --duration 20

Use the same --duration / --min-commands you will pass to dataset-generator.
"""

import argparse
import asyncio
import logging
import os
import sys
import time
from pathlib import Path

NORMA_CORE = Path(os.environ.get("NORMA_CORE", Path.home() / "norma-core"))
sys.path.insert(0, str(NORMA_CORE))

from software.station.shared.station_py import new_station_client  # noqa: E402
from target.gen_python.protobuf.drivers.st3215 import st3215  # noqa: E402

RAM_TORQUE_ENABLE = 0x28
RAM_GOAL_POSITION = 0x2A
STILL_S = 5.0  # hard-coded in dataset-generator
FRAME_GAP_S = 0.5  # gaps are judged on our own sampling, so only real stream stalls trigger it

GREEN, YELLOW, RED, CYAN, BOLD, RESET = "\033[32m", "\033[33m", "\033[31m", "\033[36m", "\033[1m", "\033[0m"
logger = logging.getLogger("episode-monitor")

STATION_LOG = Path(os.environ.get("STATION_LOG", Path.home() / "tools/station/run.log"))


class RecorderHealth:
    """Reads Station's normvla 'Frame stats (last 100 frames)' lines (every ~10 s) from its log.

    Station silently skips every frame when a camera reconnects (it keeps waiting on the old stream);
    only a Station restart fixes it. This surfaces that while you record.
    """

    def __init__(self, path: Path):
        import re
        self.re = re.compile(r"processed=(\d+), skipped=(\d+).*?reasons: (.*?); max_diffs")
        self.path = path
        self.pos = path.stat().st_size if path.exists() else 0
        self.last = None          # (processed, skipped, unexplained, no_torque)
        self.last_time = 0.0

    def poll(self):
        if not self.path.exists():
            return
        size = self.path.stat().st_size
        if size < self.pos:       # log rotated / Station restarted
            self.pos = 0
        with open(self.path, "r", errors="replace") as f:
            f.seek(self.pos)
            chunk = f.read()
            self.pos = f.tell()
        for line in chunk.splitlines():
            m = self.re.search(line)
            if not m:
                continue
            processed, skipped = int(m.group(1)), int(m.group(2))
            reasons = dict(kv.split("=") for kv in m.group(3).split(", ") if "=" in kv)
            listed = sum(int(v) for v in reasons.values())
            no_torque = int(reasons.get("no_torque", 0))
            # skips the log line does not name = camera stream unavailable (stale after a reconnect)
            self.last = (processed, skipped, skipped - listed, no_torque)
            self.last_time = time.monotonic()

    def status(self, torque_on: bool):
        """-> (ok: bool | None, text)"""
        if self.last is None:
            return None, "recorder: waiting for Station stats (~10 s)"
        processed, skipped, unexplained, no_torque = self.last
        age = time.monotonic() - self.last_time
        if age > 30:
            return False, f"recorder: no stats for {age:.0f}s — is Station running?"
        real_skips = skipped - no_torque
        if torque_on and processed == 0 and real_skips > 0:
            why = "camera stream lost — RESTART STATION" if unexplained else "all frames skipped"
            return False, f"RECORDING BROKEN: {why} (0/100 frames recorded)"
        if torque_on and real_skips > 20:
            return False, f"recorder skipping {real_skips}/100 frames"
        if processed == 0:
            return None, "recorder idle (follower torque off)"
        return True, f"recording ok ({processed}/100 frames)"


def follower_goals(state, serial):
    for bus in state.get_buses() or []:
        info = bus.get_bus()
        if info and info.get_serial_number() == serial:
            goals, torque = [], []
            for m in sorted(bus.get_motors() or [], key=lambda m: m.get_id()):
                s = bytes(m.get_state())
                goals.append(int.from_bytes(s[RAM_GOAL_POSITION:RAM_GOAL_POSITION + 2], "little"))
                torque.append(s[RAM_TORQUE_ENABLE] if len(s) > RAM_TORQUE_ENABLE else 0)
            return goals, any(torque)
    return None, False


async def main(args):
    client = await new_station_client(args.server, logger)
    q: asyncio.Queue = asyncio.Queue()
    client.follow("st3215/inference", q)

    last_goals = None
    ep_start = None          # monotonic seconds
    last_move = None
    last_frame = None
    commands = 0
    gap_flag = False
    ep_index = 0
    saved = 0
    last_print = 0.0
    health = RecorderHealth(STATION_LOG)
    last_alert = 0.0
    last_sample = None

    print(f"{BOLD}Episode monitor{RESET}  follower={args.bus}  duration={args.duration}s  "
          f"still-to-end={STILL_S:.0f}s  min-commands={args.min_commands}")
    print("Waiting for the leader to move...\n")

    while True:
        entry = await q.get()
        if entry is None:
            print("\nstream closed")
            return
        try:
            state = st3215.InferenceStateReader(entry.Data)
        except Exception:
            continue
        now = time.monotonic()
        # Station's normvla recorder samples at update-interval (100 ms); count commands at the same rate
        # so the number matches what dataset-generator will see.
        if last_sample is not None and now - last_sample < args.sample_interval:
            continue
        last_sample = now
        goals, torque_on = follower_goals(state, args.bus)
        if goals is None:
            continue

        changed = last_goals is not None and goals != last_goals
        last_goals = goals

        if ep_start is None:
            if changed and torque_on:
                ep_start = last_move = last_frame = now
                commands = 0
                gap_flag = False
                print(f"\a\n{GREEN}{BOLD}▶ EPISODE #{ep_index} STARTED{RESET}")
        else:
            if now - last_frame > FRAME_GAP_S:
                gap_flag = True
            last_frame = now
            if changed:
                commands += 1
                last_move = now
            elapsed = now - ep_start
            still = now - last_move
            if elapsed >= args.duration and still >= STILL_S:
                ok = not gap_flag and commands >= args.min_commands
                why = "" if ok else (" (frame gap > 500 ms)" if gap_flag else f" (only {commands} < {args.min_commands} commands)")
                color = GREEN if ok else RED
                verdict = "would be SAVED" if ok else "would be DISCARDED" + why
                print(f"\a\n{color}{BOLD}■ EPISODE #{ep_index} ENDED{RESET} after {elapsed:.1f}s, "
                      f"{commands} commands — {verdict}")
                print("  Reset the scene now. Next episode starts on the next leader movement.\n")
                saved += ok
                ep_index += 1
                ep_start = None

        if now - last_print >= 0.2:
            last_print = now
            health.poll()
            ok, htxt = health.status(torque_on)
            if not torque_on:
                line = f"{RED}follower torque OFF — teleop not running, nothing is recorded{RESET}"
            elif ep_start is None:
                line = f"{CYAN}IDLE{RESET} — episodes ended: {ep_index} (ok {saved}). Move the leader to start #{ep_index}"
            else:
                elapsed = now - ep_start
                still = now - last_move
                need = max(0.0, args.duration - elapsed)
                state_txt = (f"{YELLOW}still {still:4.1f}s / {STILL_S:.0f}s{RESET}" if still >= 0.3
                             else f"{GREEN}moving{RESET}")
                tail = (f"min time left {need:4.1f}s" if need > 0
                        else f"{BOLD}time reached — hold still {max(0.0, STILL_S - still):.1f}s more to end{RESET}")
                line = (f"{BOLD}REC #{ep_index}{RESET}  {elapsed:5.1f}s  {state_txt}  cmds={commands:4d}  {tail}")
            hcol = GREEN if ok else (RED + BOLD if ok is False else YELLOW)
            line += f"  | {hcol}{htxt}{RESET}"
            if ok is False and now - last_alert > 5:
                last_alert = now
                print(f"\a\n{RED}{BOLD}!! {htxt}{RESET}")
            sys.stdout.write("\r\033[K" + line)
            sys.stdout.flush()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--server", default="localhost")
    p.add_argument("--bus", default="5B61034577", help="follower bus serial")
    p.add_argument("--duration", type=float, default=45, help="same as dataset-generator -episode.duration")
    p.add_argument("--sample-interval", type=float, default=0.1, help="station.yaml inference update-interval (s)")
    p.add_argument("--min-commands", type=int, default=100, help="same as -episode.min-commands")
    try:
        asyncio.run(main(p.parse_args()))
    except KeyboardInterrupt:
        print()
