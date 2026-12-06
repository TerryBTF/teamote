#!/usr/bin/env python3
"""Replay one ElRobot episode (joint trajectory only, no images) offline or on NormaCore Station.

Hardware mode: refuses to run while teleop runs, enables follower torque (position control), moves
slowly to the first frame and requires every joint within --start-tolerance steps before replaying
the recorded actions at the dataset fps. On abort it holds the current pose.

Policy mode (--policy CKPT): same alignment and execution path, but actions come from a SmolVLA
checkpoint: every n_action_steps it reads the live Station frame (follower position_norm + the two
224x224 camera JPEGs, i.e. exactly the training inputs), infers a chunk and executes it at the
dataset fps. The GT replay is thus the "perfect model" test of the very same control path."""

import argparse
import asyncio
import csv
import itertools
import json
import logging
import math
import os
from pathlib import Path
import sys
import time


# First dataset location that exists (team members keep it in different places).
_DATASETS = (Path.home() / 'datasets/hf/Hackthon-OOD', Path.home() / 'Hackthon/elrobot-teabag-lerobot-v2.1')
DEFAULT_DATASET = next((p for p in _DATASETS if p.exists()), _DATASETS[0])
DEFAULT_REPO = Path(__file__).resolve().parents[1]
MOTOR_IDS = tuple(range(1, 9))
GRIPPER_ID = 8
# M8 goal limits = min/max of the M8 `action` in Hackthon-OOD episode 1 (encoder steps).
M8_GOAL_RANGE = (1230, 2822)
# Moving to the first frame: slow, gentle profile (ST3215 units), and how long to wait for it.
ALIGN_SPEED, ALIGN_ACCEL, ALIGN_TIMEOUT_S = 400, 10, 15.0
ENCODER_MODULUS = 4096
# Follower calibration from the original ElRobot tea-bag Parquet recordings, M1–M8.
RECORDED_RANGES = (
    (1038, 3058), (977, 3119), (867, 3229), (887, 3209),
    (122, 3974), (1018, 3078), (499, 3597), (1210, 2886),
)
LOGGER = logging.getLogger('replay')


def read_episode(root, number):
    import pyarrow.parquet as pq

    info = json.loads((root / 'meta/info.json').read_text())
    if info['codebase_version'] != 'v2.1' or info['fps'] != 10:
        raise ValueError('Expected the LeRobot v2.1 ElRobot dataset recorded at 10 Hz')
    if not 1 <= number <= info['total_episodes']:
        raise ValueError(f'Episode number must be in 1–{info["total_episodes"]}')
    index = number - 1
    part = info['data_path'].format(episode_index=index, episode_chunk=index // info['chunks_size'])
    rows = pq.read_table(root / part, columns=[
        'episode_index', 'frame_index', 'timestamp', 'observation.state', 'action', 'task_index',
    ]).to_pylist()
    if not rows:
        raise ValueError('Episode is empty')
    for i, row in enumerate(rows):
        if (row['episode_index'] != index or row['frame_index'] != i
                or not math.isclose(row['timestamp'], i / info['fps'], abs_tol=0.0001)):
            raise ValueError(f'Unexpected episode index, frame index, or timestamp at frame {i}')
        for field in ('observation.state', 'action'):
            values = row[field]
            if len(values) != len(MOTOR_IDS) or any(not 0 <= v <= 1 for v in values):
                raise ValueError(f'Invalid {field} at frame {i}; expected eight values in [0, 1]')
    tasks = {item['task_index']: item['task'] for item in map(
        json.loads, (root / 'meta/tasks.jsonl').read_text().splitlines())}
    task_ids = {row['task_index'] for row in rows}
    if len(task_ids) != 1:
        raise ValueError('Expected a single task prompt in this episode')
    return rows, info['fps'], tasks[task_ids.pop()]


def encoder_steps(positions):
    return tuple(round(lo + value * ((hi - lo) % ENCODER_MODULUS)) % ENCODER_MODULUS
                 for value, (lo, hi) in zip(positions, RECORDED_RANGES))


GRIPPER_FAST = (3400, 254)  # max speed / acceleration, as in the binary-gripper teleop
# Binary gripper during replay: dataset M8 action (fraction of the follower range) above this -> open.
# 0.21 ~ the teleop's 20 % leader threshold mapped onto the follower arc.
GRIPPER_THRESHOLD, GRIPPER_OPEN, GRIPPER_CLOSED = 0.21, 2822, 1230


def build_targets(rows, fps, rate, binary_gripper):
    """Reference states and goals (encoder steps) at `rate` Hz from an episode recorded at `fps` Hz.

    Arm joints: linear interpolation between consecutive frames; each value keeps its own timestamp
    (control step i is at time i/rate, between frames floor(i*fps/rate) and the next), so nothing is
    shifted earlier. Gripper with binary_gripper: open/closed from the frame's own action, held between
    frames (not interpolated)."""
    if rate % fps:
        raise ValueError(f'--rate must be a multiple of the dataset fps ({fps})')
    k = rate // fps
    states = [r['observation.state'] for r in rows]
    actions = [r['action'] for r in rows]
    reference, goals = [], []
    for i in range((len(rows) - 1) * k + 1):
        j, a = divmod(i, k)
        a /= k
        nxt = min(j + 1, len(rows) - 1)
        lerp = lambda seq: [x + a * (y - x) for x, y in zip(seq[j], seq[nxt])]
        reference.append(encoder_steps(lerp(states)))
        goal = list(encoder_steps(lerp(actions)))
        if binary_gripper:
            goal[GRIPPER_ID - 1] = GRIPPER_OPEN if actions[j][GRIPPER_ID - 1] > GRIPPER_THRESHOLD else GRIPPER_CLOSED
        goals.append(tuple(goal))
    return reference, goals


def step_distance(a, b):
    distance = abs(a - b) % ENCODER_MODULUS
    return min(distance, ENCODER_MODULUS - distance)


def teleop_processes():
    """PIDs of running teleop programs (they would fight the replay for the follower)."""
    found = []
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():
            continue
        try:
            argv = [a.decode(errors='replace') for a in (proc / 'cmdline').read_bytes().split(b'\0') if a]
            cwd = os.readlink(proc / 'cwd') if 'main.py' in argv else ''
        except OSError:
            continue
        # our fork: ".../src/teleop/main.py"; norma-core example: "main.py" run inside st3215-remote-teleop-py
        if any(a.endswith('teleop/main.py') for a in argv) or ('main.py' in argv and 'teleop' in cwd):
            found.append(int(proc.name))
    return found


class SmolVLARunner:
    """Model inference = the action source in --policy mode (everything downstream is shared with replay).

    Observation is built exactly like the training data: follower position_norm (8) as observation.state,
    Station's recorded 224x224 JPEGs as observation.images.wrist / .third_person, the task prompt as text.
    Returns n_action_steps actions (position fractions in [0, 1], same as dataset `action`)."""

    IMAGE_KEYS = ('observation.images.wrist', 'observation.images.third_person')  # Station images[0], [1]

    def __init__(self, path, device, task, n_action_steps=None):
        import torch
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        from lerobot.policies.factory import make_pre_post_processors
        self.torch, self.task = torch, task
        t0 = time.monotonic()
        self.policy = SmolVLAPolicy.from_pretrained(str(path)).to(device).eval()
        self.pre, self.post = make_pre_post_processors(
            self.policy.config, str(path), preprocessor_overrides={'device_processor': {'device': device}})
        cfg = self.policy.config
        # Execute only the first n actions of each predicted chunk, then infer again (default: the model's own
        # n_action_steps). E.g. chunk_size 30 with n_action_steps 15 re-plans halfway through each chunk.
        self.n_steps = n_action_steps or cfg.n_action_steps
        if not 1 <= self.n_steps <= cfg.chunk_size:
            raise ValueError(f'--n-action-steps must be in 1–{cfg.chunk_size} (model chunk_size)')
        missing = set(self.IMAGE_KEYS) - set(cfg.input_features)
        if missing or cfg.output_features['action'].shape != (len(MOTOR_IDS),):
            raise ValueError(f'Checkpoint inputs/outputs do not match this robot (missing {missing})')
        print(f'Policy loaded in {time.monotonic() - t0:.1f}s: chunk_size {cfg.chunk_size}, '
              f'n_action_steps {self.n_steps}, task prompt {task!r}', flush=True)

    def infer(self, state_norm, jpegs):
        import io
        import numpy as np
        from PIL import Image
        torch = self.torch
        obs = {'observation.state': torch.tensor(state_norm, dtype=torch.float32), 'task': self.task}
        for key, jpeg in zip(self.IMAGE_KEYS, jpegs):
            arr = np.asarray(Image.open(io.BytesIO(jpeg)).convert('RGB'))
            obs[key] = torch.from_numpy(arr.copy()).permute(2, 0, 1).float() / 255.0
        with torch.inference_mode():
            self.policy.reset()
            chunk = self.post(self.policy.predict_action_chunk(self.pre(obs)))
        chunk = chunk.reshape(-1, len(MOTOR_IDS)).float().cpu().numpy()[: self.n_steps]
        return [tuple(min(1.0, max(0.0, float(v))) for v in row) for row in chunk]

    def warmup(self):
        t0 = time.monotonic()
        import io
        from PIL import Image
        buf = io.BytesIO()
        Image.new('RGB', (224, 224)).save(buf, format='JPEG')
        self.infer([0.5] * len(MOTOR_IDS), [buf.getvalue()] * 2)
        print(f'Policy warm-up inference {1000 * (time.monotonic() - t0):.0f} ms', flush=True)


def ideal_replay(reference, goals, fps, log):
    """Ideal zero-order hold with instantaneous motion after each sampled observation."""
    actual = reference[0]
    for index, (expected, target) in enumerate(zip(reference, goals)):
        log(index, index / fps, expected, target, actual)
        actual = target


async def station_replay(args, reference, goals, fps, log, runner=None, hooks=None):
    """Align to reference[0], then execute `goals` at `fps` (or the policy). Returns False if hooks.ready()
    declined to start (user quit), True after a full run. hooks (optional): async ready() after alignment,
    started() right before the first command, finished() right after the last one."""
    # Use the same Station client, message decoder, and bus writer as the repo's teleop.
    sys.path.insert(0, str(args.repo / 'src/teleop'))
    from main import BusReader, new_station_client
    from commands import send_motor_commands, set_torque
    from config import MAX_DATA_AGE_NS, MotorConfig
    from mirror import MotorCommand, STATUS_VOLTAGE_BIT, speed_and_accel_for_distance
    from state import RAM_PRESENT_CURRENT, RAM_TORQUE_ENABLE, find_bus, parse_motor_state

    config = MotorConfig()
    client = await new_station_client(args.server, LOGGER)
    reader = BusReader(client, label='follower')
    reader_task = asyncio.create_task(reader.run())
    commanded = False

    # Policy mode: live observations from Station's recorder stream (the same frames the dataset was
    # exported from). Frames only exist while follower torque is on.
    observation = {'frame': None, 'stamp': 0}

    async def follow_observations():
        from target.gen_python.protobuf.drivers.inferences import normvla
        queue = asyncio.Queue()
        client.follow('inference/normvla', queue)
        while True:
            entry = await queue.get()
            if entry is None:
                raise RuntimeError('Station observation stream closed')
            try:
                observation['frame'] = normvla.FrameReader(entry.Data)
                observation['stamp'] = time.monotonic_ns()
            except Exception:
                LOGGER.exception('Could not decode an observation frame')

    obs_task = asyncio.create_task(follow_observations()) if runner else None

    def latest_observation():
        frame = observation['frame']
        age_ms = (time.monotonic_ns() - observation['stamp']) / 1e6
        if frame is None or age_ms > 300:
            raise RuntimeError(f'No fresh observation from Station (age {age_ms:.0f} ms)')
        joints = frame.get_joints()
        images = frame.get_images()
        if len(joints) != len(MOTOR_IDS) or len(images) != len(SmolVLARunner.IMAGE_KEYS):
            raise RuntimeError(f'Observation has {len(joints)} joints / {len(images)} images, '
                               f'expected {len(MOTOR_IDS)} / {len(SmolVLARunner.IMAGE_KEYS)}')
        return [j.get_position_norm() for j in joints], [bytes(im.get_jpeg()) for im in images]

    def read_motors(*, enforce_protection=True):
        if reader_task.done():
            reader_task.result()
            raise RuntimeError('Follower telemetry stopped')
        if reader.latest is None or time.monotonic_ns() - reader.latest_stamp_ns > MAX_DATA_AGE_NS:
            raise RuntimeError('Follower telemetry is missing or stale')
        bus = find_bus(reader.latest, args.follower_bus)
        if bus is None:
            raise RuntimeError(f'Follower bus {args.follower_bus} is missing')
        by_id = {motor.get_id(): motor for motor in bus.get_motors() or []}
        motors = []
        for motor_id, calibration in zip(MOTOR_IDS, RECORDED_RANGES):
            motor = by_id.get(motor_id)
            if motor is None:
                raise RuntimeError(f'Follower M{motor_id} is missing')
            raw = bytes(motor.get_state())
            if len(raw) < RAM_PRESENT_CURRENT + 2 or not raw[RAM_TORQUE_ENABLE]:
                raise RuntimeError(f'Follower M{motor_id} has incomplete telemetry or torque is off')
            state = parse_motor_state(motor)
            if (state.range_min, state.range_max) != calibration:
                raise RuntimeError(f'Follower M{motor_id} calibration differs from the recording')
            if enforce_protection and (state.error_status & ~STATUS_VOLTAGE_BIT
                                       or state.current >= config.get_current_threshold(motor_id)):
                raise RuntimeError(f'Follower M{motor_id} reported a fault or high current')
            motors.append(state)
        return motors

    async def send(commands):
        await asyncio.wait_for(send_motor_commands(client, args.follower_bus, commands), timeout=0.2)

    try:
        deadline = time.monotonic() + 10
        while reader.latest is None:
            if reader_task.done():
                reader_task.result()
            if time.monotonic() >= deadline:
                raise RuntimeError('No Station telemetry within 10 seconds')
            await asyncio.sleep(0.02)

        # Position control needs the servos' torque enabled (motor driven, holds its goal).
        await set_torque(client, args.follower_bus, list(MOTOR_IDS), enable=True)
        commanded = True
        await asyncio.sleep(0.3)

        # Move to the first frame under position control, slowly, then require alignment:
        # every joint within --start-tolerance steps, stable over 4 consecutive samples.
        start_pose = reference[0]
        print(f'Moving follower to the first frame (speed {ALIGN_SPEED}) ...', flush=True)
        await send([MotorCommand(motor_id=i, goal=g, speed=ALIGN_SPEED, accel=ALIGN_ACCEL)
                    for i, g in zip(MOTOR_IDS, start_pose)])
        deadline = time.monotonic() + ALIGN_TIMEOUT_S
        aligned_samples = 0
        while True:
            motors = read_motors()
            errors = [step_distance(motor.present_position, expected)
                      for motor, expected in zip(motors, start_pose)]
            aligned_samples = aligned_samples + 1 if max(errors) <= args.start_tolerance else 0
            if aligned_samples >= 4:
                break
            if time.monotonic() >= deadline:
                bad = ', '.join(f'M{i}: {e} steps ({e * 360 / ENCODER_MODULUS:.1f}°)'
                                for i, e in zip(MOTOR_IDS, errors) if e > args.start_tolerance)
                raise RuntimeError(f'First frame not reached within {ALIGN_TIMEOUT_S:.0f}s '
                                   f'(tolerance {args.start_tolerance} steps): {bad}. Replay not started.')
            await asyncio.sleep(1 / fps)
        if runner is None:
            then = 'Replaying ...'
        elif args.max_steps is None:
            then = 'Policy running — press Ctrl+C to stop (the arm holds its pose).'
        else:
            then = f'Policy running for {args.max_steps} steps (Ctrl+C stops earlier).'
        if hooks is not None:
            then = 'Waiting for SPACE.'
        print(f'First frame aligned: max error {max(errors)} steps '
              f'({max(errors) * 360 / ENCODER_MODULUS:.1f}°). {then}', flush=True)
        if hooks is not None:
            if not await hooks.ready():
                return False
            hooks.started()

        start = time.monotonic()
        # GT replay: the recorded episode's length. Policy mode: no limit unless --max-steps was given —
        # it runs until the user stops it with Ctrl+C (the arm then holds its pose).
        total = len(goals) if runner is None else args.max_steps
        pending = []  # policy mode: actions of the current chunk not yet executed
        loop = asyncio.get_running_loop()
        for index in (range(total) if total is not None else itertools.count()):
            expected = reference[min(index, len(reference) - 1)]
            if runner is None:
                target = goals[index]
            else:
                if not pending:
                    # Inference happens here, at the chunk boundary. The arm holds its last goal while
                    # the model runs; the frame schedule restarts after it, so the inference time is
                    # never counted as a missed control period.
                    state_norm, jpegs = latest_observation()
                    t_inf = time.monotonic()
                    chunk = await loop.run_in_executor(None, runner.infer, state_norm, jpegs)
                    inference_ms = 1000 * (time.monotonic() - t_inf)
                    pending = [encoder_steps(a) for a in chunk]
                    if getattr(args, 'binary_gripper', False):
                        # Binary gripper interface: model's M8 output above the threshold -> open, else closed.
                        pending = [p[:GRIPPER_ID - 1]
                                   + (GRIPPER_OPEN if a[GRIPPER_ID - 1] > args.gripper_threshold else GRIPPER_CLOSED,)
                                   + p[GRIPPER_ID:] for p, a in zip(pending, chunk)]
                    start = time.monotonic() - index / fps
                    print(f'frame {index:4d}: inferred {len(pending)} actions in {inference_ms:.0f} ms', flush=True)
                    # Sanity limit on the arm joints (gripper excluded: its goal is legitimately far from
                    # its position while squeezing an object).
                    present = [m.present_position for m in read_motors()]
                    jumps = [step_distance(p, g) for p, g in zip(present[:7], pending[0][:7])]
                    if max(jumps) > args.max_jump:
                        worst = jumps.index(max(jumps)) + 1
                        raise RuntimeError(f'Policy asked M{worst} to jump {max(jumps)} steps '
                                           f'(> --max-jump {args.max_jump}); stopping.')
                target = pending.pop(0)
            due = start + index / fps
            await asyncio.sleep(max(0.0, due - time.monotonic()))
            now = time.monotonic()
            if now - due >= 1 / fps:
                raise RuntimeError(f'Replay missed a full frame period at frame {index}')
            motors = read_motors()
            actual = tuple(motor.present_position for motor in motors)
            # M8 (gripper): clip the goal to its min/max.
            m8_min, m8_max = M8_GOAL_RANGE
            target = target[:GRIPPER_ID - 1] + (min(m8_max, max(m8_min, target[GRIPPER_ID - 1])),) + target[GRIPPER_ID:]
            log(index, now - start, expected, target, actual)
            commands = []
            for motor_id, motor, goal in zip(MOTOR_IDS, motors, target):
                if goal == motor.target_position:
                    continue
                distance = step_distance(motor.present_position, goal)
                speed, accel = speed_and_accel_for_distance(distance, config)
                if getattr(args, 'binary_gripper', False) and motor_id == GRIPPER_ID:
                    speed, accel = GRIPPER_FAST  # same as the binary-gripper teleop
                commands.append(MotorCommand(motor_id=motor_id, goal=goal, speed=speed, accel=accel))
            if commands:
                commanded = True
                await send(commands)
        if hooks is not None:
            hooks.finished()
            print('Replay done.', flush=True)
            return True
        if args.release_at_end:
            await set_torque(client, args.follower_bus, list(MOTOR_IDS), enable=False)
            print('Replay done; follower torque released.', flush=True)
        else:
            print('Replay done; follower holds the last pose (torque stays on).', flush=True)
    except (Exception, asyncio.CancelledError):
        if commanded:
            try:
                motors = read_motors(enforce_protection=False)
                await send([MotorCommand(motor_id=i, goal=m.present_position)
                            for i, m in zip(MOTOR_IDS, motors)])
            except Exception as exc:
                LOGGER.warning('Could not send hold position after abort: %s', exc)
        raise
    finally:
        reader_task.cancel()
        if obs_task:
            obs_task.cancel()
        await asyncio.gather(reader_task, *([obs_task] if obs_task else []), return_exceptions=True)


def parse_episode_list(spec, total):
    """'1-69', '3,5,7-9' or None (all) -> sorted episode numbers (1-based)."""
    if not spec:
        return list(range(1, total + 1))
    out = set()
    for part in spec.split(','):
        lo, _, hi = part.strip().partition('-')
        out.update(range(int(lo), int(hi or lo) + 1))
    bad = [e for e in out if not 1 <= e <= total]
    if bad:
        raise ValueError(f'Episodes out of range 1–{total}: {bad}')
    return sorted(out)


class RecordSession:
    """~/datasets/<name>/episodes.json, compatible with scripts/record_episodes.py --export-only.

    Adds `processed` (source episodes already handled, kept or dropped) so a re-run resumes and appends."""

    def __init__(self, path, dataset, rate):
        self.path = path
        if path.exists():
            self.data = json.loads(path.read_text())
        else:
            self.data = {'task': None, 'source_dataset': str(dataset), 'rate_hz': rate, 'episodes': []}
        self.data.setdefault('processed', [])

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix('.tmp')
        tmp.write_text(json.dumps(self.data, indent=2))
        tmp.replace(self.path)


async def batch_record(args, session):
    """Replay many episodes back to back while Station records; log each replay's frame span."""
    sys.path.insert(0, str(args.repo / 'src/teleop'))
    from main import new_station_client
    info = json.loads((args.dataset / 'meta/info.json').read_text())
    todo = [e for e in parse_episode_list(args.episodes, info['total_episodes'])
            if e not in session.data['processed']]
    kept = session.data['episodes']
    print(f'Dataset {args.dataset} -> {session.path} | {len(kept)} kept so far, {len(todo)} to go | '
          f'{args.rate} Hz, linear interpolation, binary gripper', flush=True)
    print("Keys while waiting: SPACE = start replay+record, '-' = drop the last kept episode, '=' = quit",
          flush=True)

    client = await new_station_client(args.server, LOGGER)
    pointer = {'id': None}

    async def follow_pointer():
        queue = asyncio.Queue()
        client.follow('inference-states', queue)
        while True:
            entry = await queue.get()
            if entry is None:
                raise RuntimeError('Station pointer stream closed')
            pointer['id'] = int.from_bytes(bytes(entry.ID.ID), 'little')

    pointer_task = asyncio.create_task(follow_pointer())
    keys = asyncio.Queue()
    loop = asyncio.get_running_loop()
    loop.add_reader(sys.stdin.fileno(), lambda: keys.put_nowait(os.read(sys.stdin.fileno(), 1)))

    def drop_last():
        if kept:
            gone = kept.pop()
            session.save()
            print(f"  dropped episode {gone['source_episode']} ({len(kept)} kept)", flush=True)
        else:
            print('  nothing to drop', flush=True)

    async def wait_keys(prompt):
        while not keys.empty():
            keys.get_nowait()
        print(prompt, flush=True)
        while True:
            key = await keys.get()
            if key == b' ':
                return True
            if key == b'-':
                drop_last()
            elif key == b'=':
                return False

    class Hooks:
        def __init__(self, ep, task):
            self.ep, self.task, self.t0, self.start_ptr = ep, task, None, None

        async def ready(self):
            return await wait_keys(f"Episode {self.ep} aligned. SPACE = start, '-' = drop last kept, '=' = quit")

        def started(self):
            self.t0, self.start_ptr = time.monotonic(), pointer['id']

        def finished(self):
            if self.start_ptr is None or pointer['id'] is None:
                raise RuntimeError('No Station frame pointer — is Station running?')
            kept.append({'start': self.start_ptr, 'end': pointer['id'],
                         'seconds': round(time.monotonic() - self.t0, 1), 'wall_time': time.strftime('%H:%M:%S'),
                         'source_episode': self.ep, 'task': self.task})
            session.data['processed'].append(self.ep)
            session.save()
            print(f'  kept episode {self.ep}: frames {self.start_ptr}->{pointer["id"]} ({len(kept)} kept)',
                  flush=True)

    try:
        while pointer['id'] is None:
            await asyncio.sleep(0.05)
        for ep in todo:
            rows, fps, task = read_episode(args.dataset, ep)
            reference, goals = build_targets(rows, fps, args.rate, binary_gripper=True)
            print(f'\nEpisode {ep}: prompt {task!r}, {len(rows)} frames @ {fps} Hz -> {len(goals)} steps @ '
                  f'{args.rate} Hz. Moving to its first frame ...', flush=True)
            if not await station_replay(args, reference, goals, args.rate, lambda *a: None, None,
                                        Hooks(ep, task)):
                print('Quit. Re-run the same command to continue (appends).', flush=True)
                return
        await wait_keys("All requested episodes done. '-' = drop the last kept episode, '=' = quit")
    finally:
        loop.remove_reader(sys.stdin.fileno())
        pointer_task.cancel()
        await asyncio.gather(pointer_task, return_exceptions=True)


def run_batch(args):
    import termios
    import tty
    args.binary_gripper = True
    running = teleop_processes()
    if running:
        print(f'Teleop is running (pid {", ".join(map(str, running))}); stop it first.', file=sys.stderr)
        return 1
    session = RecordSession(args.datasets_dir / args.record_name / 'episodes.json', args.dataset, args.rate)
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        asyncio.run(batch_record(args, session))
    except KeyboardInterrupt:
        print('\nInterrupted. Kept episodes are saved; re-run to continue (appends).', file=sys.stderr)
        return 130
    except (OSError, RuntimeError, ValueError, ImportError) as exc:
        print(f'\nStopped: {exc}\nKept episodes are saved; re-run to continue with this episode.', file=sys.stderr)
        return 1
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
    kept = session.data['episodes']
    print(f'\n{len(kept)} episodes kept in {session.path}. Export with:\n'
          f'  cd ~/norma-core/software/station/examples/st3215-remote-teleop-py && uv run --with pyarrow python '
          f'{args.repo}/scripts/record_episodes.py --name {args.record_name} --task "<task>" --export-only')
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=DEFAULT_DATASET)
    parser.add_argument('--episode', type=int, help='Episode number, starting at 1 (single replay / policy)')
    parser.add_argument('--csv', type=Path, help='Optional new file for the tracking trace')
    parser.add_argument('--hardware', action='store_true', help='Send commands to the physical follower')
    parser.add_argument('--server', help='NormaCore Station address (hardware only)')
    parser.add_argument('--follower-bus', help='Explicit follower bus serial (hardware only)')
    parser.add_argument('--repo', type=Path, default=DEFAULT_REPO)
    parser.add_argument('--release-at-end', action='store_true',
                        help='Disable follower torque after a successful replay (default: hold the last pose)')
    parser.add_argument('--start-tolerance', type=int, default=20, help='Initial tolerance in encoder steps')
    parser.add_argument('--start-frame', type=int, default=0,
                        help='Frame of the episode to align to and start from (default 0)')
    policy = parser.add_argument_group('policy mode (actions from a model instead of the dataset)')
    policy.add_argument('--policy', type=Path,
                        help='LeRobot SmolVLA checkpoint dir (e.g. ~/models/smolvla-best-5000-migrated); '
                             'the episode then only provides the first-frame pose to align to')
    policy.add_argument('--task', help='Prompt for the policy (default: the episode\'s task, e.g. "1")')
    policy.add_argument('--device', default='cuda')
    policy.add_argument('--fps', type=float,
                        help='Control rate in Hz for the policy actions (default: the dataset fps, 10). '
                             'Must match the rate the model was trained at, e.g. 30 for a 30 Hz model')
    policy.add_argument('--n-action-steps', type=int,
                        help='Execute this many actions of each predicted chunk, then infer again '
                             '(default: the model\'s n_action_steps)')
    policy.add_argument('--max-steps', type=int, help='Stop after this many control steps (default: no limit, stop with Ctrl+C)')
    policy.add_argument('--max-jump', type=int, default=800,
                        help='Abort if a predicted arm-joint goal is this many steps from the current position')
    policy.add_argument('--binary-gripper', action='store_true',
                        help=f'Binary gripper: model M8 output > --gripper-threshold -> {GRIPPER_OPEN} (open), '
                             f'else {GRIPPER_CLOSED} (closed), at max speed. Default: continuous (unchanged)')
    policy.add_argument('--gripper-threshold', type=float, default=GRIPPER_THRESHOLD,
                        help=f'Threshold on the model gripper output for --binary-gripper (default {GRIPPER_THRESHOLD})')
    record = parser.add_argument_group('replay + record (regenerate data while Station records)')
    record.add_argument('--record-name', help='Replay episodes back to back and log each replay into '
                                              '~/datasets/<name>/episodes.json (appends; re-run resumes)')
    record.add_argument('--episodes', help='Which episodes, e.g. "1-69" or "3,5,7-9" (default: all)')
    record.add_argument('--rate', type=int, default=30, help='Control rate in Hz for replay+record (default 30)')
    record.add_argument('--datasets-dir', type=Path, default=Path.home() / 'datasets')
    args = parser.parse_args()
    if args.record_name:
        if args.policy:
            parser.error('--record-name replays the dataset; it cannot be combined with --policy')
        if not args.hardware or not args.server or not args.follower_bus or args.follower_bus == 'auto':
            parser.error('--record-name needs --hardware --server <host> --follower-bus <serial>')
        return run_batch(args)
    if args.episode is None:
        parser.error('--episode is required (or use --record-name for replay + record)')
    if args.policy and not args.hardware:
        parser.error('--policy needs --hardware (live observations come from Station)')
    if args.hardware and (not args.server or not args.follower_bus or args.follower_bus == 'auto'):
        parser.error('--hardware requires --server and an explicit --follower-bus serial')
    if (args.fps or args.n_action_steps) and not args.policy:
        parser.error('--fps / --n-action-steps only apply to --policy mode')
    if args.start_tolerance < 0:
        parser.error('--start-tolerance must be nonnegative')

    trace = None
    try:
        rows, fps, task = read_episode(args.dataset, args.episode)
        if args.fps:
            fps = args.fps  # policy control rate; the episode then only supplies the start pose
        if not 0 <= args.start_frame < len(rows):
            raise ValueError(f'--start-frame must be in 0–{len(rows) - 1} for episode {args.episode}')
        # Everything (alignment pose, GT actions, reference for logging) starts at --start-frame.
        rows = rows[args.start_frame:]
        reference = [encoder_steps(row['observation.state']) for row in rows]
        goals = [encoder_steps(row['action']) for row in rows]
        mode = ('policy ' + str(args.policy) if args.policy else 'hardware') if args.hardware else 'ideal offline'
        print(f'Episode {args.episode} from frame {args.start_frame} | prompt {task} | {len(rows)} frames '
              f'at {fps} Hz | {mode}', flush=True)
        print(f'Start pose (M1–M8, encoder steps): {reference[0]}', flush=True)
        if args.csv:
            args.csv.parent.mkdir(parents=True, exist_ok=True)
            if args.csv.exists():  # never overwrite an earlier trace: add a timestamp instead
                args.csv = args.csv.with_name(f'{args.csv.stem}_{time.strftime("%H%M%S")}{args.csv.suffix}')
            print(f'Trace: {args.csv}', flush=True)
        # Policy mode compares nothing: the trace only holds what the model commanded and where the arm was.
        # GT replay additionally logs the recorded state and the error against it.
        policy_mode = bool(args.policy)
        columns = ('goal', 'actual') if policy_mode else ('reference', 'goal', 'actual', 'abs_error')
        if args.csv:
            trace = args.csv.open('x', newline='')
            writer = csv.writer(trace)
            writer.writerow(['frame', 'elapsed_s', *(f'{name}_m{i}' for name in columns for i in MOTOR_IDS)])
        errors = []

        def log(frame, elapsed, expected, target, actual):
            if policy_mode:
                row = [*target, *actual]
            else:
                per_joint = [step_distance(a, b) for a, b in zip(expected, actual)]
                errors.extend(per_joint)
                row = [*expected, *target, *actual, *per_joint]
            if trace:
                writer.writerow([frame, f'{elapsed:.6f}', *row])
                trace.flush()

        if args.hardware:
            running = teleop_processes()
            if running:
                raise RuntimeError(f'Teleop is running (pid {", ".join(map(str, running))}); stop it first '
                                   '— it would fight the replay for the follower.')
            if not (args.repo / 'src/teleop/main.py').is_file():
                raise ValueError(f'ElRobot teleop sources not found under {args.repo}')
            runner = None
            if args.policy:
                # Load and warm up before touching the arm, so the first chunk isn't slow.
                runner = SmolVLARunner(args.policy.expanduser(), args.device, args.task or task,
                                       args.n_action_steps)
                runner.warmup()
            asyncio.run(station_replay(args, reference, goals, fps, log, runner))
        else:
            ideal_replay(reference, goals, fps, log)
        if errors:
            print(f'Tracking error (actual vs. recorded episode): mean {sum(errors) / len(errors):.1f} steps '
                  f'({sum(errors) / len(errors) * 360 / ENCODER_MODULUS:.1f}°), peak {max(errors)} steps')
    except KeyboardInterrupt:
        print('Replay interrupted.', file=sys.stderr)
        return 130
    except (OSError, RuntimeError, ValueError, ImportError) as exc:
        print(f'Replay stopped: {exc}', file=sys.stderr)
        return 1
    finally:
        if trace:
            trace.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
