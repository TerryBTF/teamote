"""ReplayVLAPolicy: vla_execute replays a recorded teleop trajectory on the real follower arm.

Stand-in for a trained VLA, picking by slot: the box holds two tea packets side by side, and the
dataset has one kind of recording per slot. Claude looks at the table camera, decides which side
(left / right in the image) holds the requested tea, and calls vla_execute(side=...). The side
picks a recorded episode and scripts/replay_episode.py's hardware path runs it: slow move to the
episode's first pose (must align within VLA_REPLAY_START_TOLERANCE steps), then the recorded actions
at the dataset rate, with the same protection as teleop (fault / current checks). A stop (✋ gesture,
"stop", Ctrl+C) cancels it and the arm holds its current pose; at the end the arm holds the last
pose (torque stays on).

Hackthon-OOD: dataset task "1" (episodes 1-28, 58-69) grabs the RIGHT slot, task "2" (episodes
29-57) grabs the LEFT slot (checked on the third-person frames; the task label is the slot, not the
tea). Defaults: left = episode 29, right = episode 1 (both run on the real arm; alternatives: right
23, 15, 24, 21 = the most typical right-slot recordings; left 37, 48, 38). The box must stand where it
stood during recording. Teleop must not be running (it would fight the replay for the follower).

    VLA_POLICY=voice_agent.replay_policy:ReplayVLAPolicy

Env (all optional):
    VLA_REPLAY_SIDES     "left=29,right=1"
    VLA_REPLAY_DATASET   local LeRobot v2.1 dataset (default: replay_episode.DEFAULT_DATASET)
    STATION_SERVER       localhost        STATION_FOLLOWER_BUS   5B61034577
    VLA_REPLAY_START_TOLERANCE  first-pose tolerance in encoder steps (default 20)
    VLA_REPLAY_DRY_RUN=1 compute the replay offline, no arm motion (for testing the agent)
"""

from __future__ import annotations

import asyncio
import csv
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

from .vla_policy import GetFrame, VLAPolicy, VLARequest, VLAResult

REPO = Path(__file__).resolve().parents[2]
DEFAULT_SIDES = "left=29,right=1"


def _parse_sides(spec: str) -> dict[str, int]:
    """"left=29,right=1" -> {"left": 29, "right": 1}."""
    out = {}
    for part in spec.replace(";", ",").split(","):
        if part.strip():
            side, _, ep = part.partition("=")
            out[side.strip().lower()] = int(ep)
    if not out:
        raise ValueError(f"VLA_REPLAY_SIDES has no entries: {spec!r}")
    return out


class ReplayVLAPolicy(VLAPolicy):
    target = "side"

    def __init__(self) -> None:
        super().__init__()
        sys.path.insert(0, str(REPO / "scripts"))
        import replay_episode  # scripts/replay_episode.py

        self.rp = replay_episode
        self.side_episodes = _parse_sides(os.getenv("VLA_REPLAY_SIDES", DEFAULT_SIDES))
        self.sides = tuple(self.side_episodes)
        self.dataset = Path(os.getenv("VLA_REPLAY_DATASET", str(replay_episode.DEFAULT_DATASET))).expanduser()
        self.dry_run = os.getenv("VLA_REPLAY_DRY_RUN", "") not in ("", "0", "false")
        self.args = SimpleNamespace(
            repo=REPO,
            server=os.getenv("STATION_SERVER", "localhost"),
            follower_bus=os.getenv("STATION_FOLLOWER_BUS", "5B61034577"),
            start_tolerance=int(os.getenv("VLA_REPLAY_START_TOLERANCE", "20")),
            release_at_end=False,  # hold the last pose
            binary_gripper=False,
            max_steps=None,
        )
        self.episodes: dict[int, tuple[list, int, str]] = {}

    def load(self) -> None:
        """Read every configured episode now, so a bad dataset path fails at startup, not mid-order."""
        for side, ep in self.side_episodes.items():
            self.episodes[ep] = self.rp.read_episode(self.dataset, ep)
            rows, fps, task = self.episodes[ep]
            print(f"  replay: {side} slot -> episode {ep} (task {task!r}, {len(rows)} frames @ {fps} Hz)"
                  f"{'  [DRY RUN]' if self.dry_run else ''}")

    def execute(self, req: VLARequest, get_frame: GetFrame, should_stop: Callable[[], bool]) -> VLAResult:
        side = (req.side or "").lower()
        if side not in self.side_episodes:
            return VLAResult(False, f"replay policy needs side = {' or '.join(self.sides)}; got {req.side!r}. "
                                    "Nothing moved.")
        ep = self.side_episodes[side]
        rows, fps, task = self.episodes.get(ep) or self.rp.read_episode(self.dataset, ep)
        reference = [self.rp.encoder_steps(r["observation.state"]) for r in rows]
        goals = [self.rp.encoder_steps(r["action"]) for r in rows]
        info = {"side": side, "episode": ep, "dataset_task": task, "frames": len(rows), "fps": fps,
                "dry_run": self.dry_run}

        trace = None
        errors: list[int] = []
        writer = None
        if req.log_dir:
            req.log_dir.mkdir(parents=True, exist_ok=True)
            trace = (req.log_dir / "replay.csv").open("w", newline="")
            writer = csv.writer(trace)
            m = self.rp.MOTOR_IDS
            writer.writerow(["frame", "elapsed_s", *(f"{n}_m{i}" for n in ("reference", "goal", "actual") for i in m)])

        def log(frame, elapsed, expected, target, actual):
            errors.extend(self.rp.step_distance(a, b) for a, b in zip(expected, actual))
            if writer:
                writer.writerow([frame, f"{elapsed:.3f}", *expected, *target, *actual])

        try:
            if self.dry_run:
                self.rp.ideal_replay(reference, goals, fps, log)
                return VLAResult(True, f"[dry run] would replay episode {ep} ({side} slot, "
                                       f"{len(rows)} frames, {len(rows) / fps:.0f} s); no arm motion", extra=info)
            running = self.rp.teleop_processes()
            if running:
                return VLAResult(False, f"teleop is running (pid {', '.join(map(str, running))}); it must be "
                                        "stopped before the arm can replay. Nothing moved.", extra=info)
            print(f"  ▶ replay episode {ep} ({side} slot): {len(rows)} frames @ {fps} Hz")
            stopped, timed_out = asyncio.run(self._run(reference, goals, fps, log, should_stop, req.max_duration_s))
        except Exception as e:
            return VLAResult(False, f"replay of episode {ep} failed, arm holds its pose: {e}", extra=info)
        finally:
            if trace:
                trace.close()

        if errors:
            info["tracking_error_mean_deg"] = round(sum(errors) / len(errors) * 360 / self.rp.ENCODER_MODULUS, 1)
        if stopped:
            return VLAResult(False, f"stopped by the user during episode {ep}; arm holds its pose", extra=info)
        if timed_out:
            return VLAResult(False, f"replay of episode {ep} exceeded {req.max_duration_s:.0f} s; arm holds its pose",
                             extra=info)
        return VLAResult(True, f"replayed the recorded {side}-slot pick (episode {ep}); arm holds "
                               "the last pose. Check the camera to see whether the packet is in the mug.", extra=info)

    async def _run(self, reference, goals, fps, log, should_stop, max_s) -> tuple[bool, bool]:
        """station_replay in a task; cancelled on stop / timeout (it then sends a hold-position command)."""
        task = asyncio.create_task(self.rp.station_replay(self.args, reference, goals, fps, log))
        t0 = time.monotonic()
        stopped = timed_out = False
        while not task.done():
            if should_stop():
                stopped = True
            elif time.monotonic() - t0 > max_s:
                timed_out = True
            if stopped or timed_out:
                task.cancel()
                break
            await asyncio.sleep(0.05)
        try:
            await task
        except asyncio.CancelledError:
            if not (stopped or timed_out):
                raise
        return stopped, timed_out
