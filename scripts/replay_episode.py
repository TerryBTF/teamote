#!/usr/bin/env python3
"""Replay one ElRobot tea-bag demonstration offline or on NormaCore Station."""

import argparse
import asyncio
import csv
import json
import logging
import math
from pathlib import Path
import sys
import time


HACKTHON = Path.home() / 'Hackthon'
MOTOR_IDS = tuple(range(1, 9))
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


def step_distance(a, b):
    distance = abs(a - b) % ENCODER_MODULUS
    return min(distance, ENCODER_MODULUS - distance)


def ideal_replay(reference, goals, fps, log):
    """Ideal zero-order hold with instantaneous motion after each sampled observation."""
    actual = reference[0]
    for index, (expected, target) in enumerate(zip(reference, goals)):
        log(index, index / fps, expected, target, actual)
        actual = target


async def station_replay(args, reference, goals, fps, log):
    # Use the same Station client, message decoder, and bus writer as the repo's teleop.
    sys.path.insert(0, str(args.repo / 'src/teleop'))
    from main import BusReader, new_station_client
    from commands import send_motor_commands
    from config import MAX_DATA_AGE_NS, MotorConfig
    from mirror import MotorCommand, STATUS_VOLTAGE_BIT, speed_and_accel_for_distance
    from state import RAM_PRESENT_CURRENT, RAM_TORQUE_ENABLE, find_bus, parse_motor_state

    config = MotorConfig()
    client = await new_station_client(args.server, LOGGER)
    reader = BusReader(client, label='follower')
    reader_task = asyncio.create_task(reader.run())
    commanded = False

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

        # Verify the start pose from live feedback without moving the arm on startup.
        for sample in range(4):
            motors = read_motors()
            errors = [step_distance(motor.present_position, expected)
                      for motor, expected in zip(motors, reference[0])]
            if max(errors) > args.start_tolerance:
                worst = errors.index(max(errors)) + 1
                raise RuntimeError(f'Start pose differs by {max(errors)} steps at M{worst}. '
                                   'Bring the follower to the printed start pose before replay.')
            if sample < 3:
                await asyncio.sleep(1 / fps)

        start = time.monotonic()
        for index, (expected, target) in enumerate(zip(reference, goals)):
            due = start + index / fps
            await asyncio.sleep(max(0.0, due - time.monotonic()))
            now = time.monotonic()
            if now - due >= 1 / fps:
                raise RuntimeError(f'Replay missed a full frame period at frame {index}')
            motors = read_motors()
            actual = tuple(motor.present_position for motor in motors)
            log(index, now - start, expected, target, actual)
            commands = []
            for motor_id, motor, goal in zip(MOTOR_IDS, motors, target):
                if goal == motor.target_position:
                    continue
                distance = step_distance(motor.present_position, goal)
                speed, accel = speed_and_accel_for_distance(distance, config)
                commands.append(MotorCommand(motor_id=motor_id, goal=goal, speed=speed, accel=accel))
            if commands:
                commanded = True
                await send(commands)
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
        await asyncio.gather(reader_task, return_exceptions=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=HACKTHON / 'elrobot-teabag-lerobot-v2.1')
    parser.add_argument('--episode', type=int, required=True, help='Episode number, starting at 1')
    parser.add_argument('--csv', type=Path, help='Optional new file for the tracking trace')
    parser.add_argument('--hardware', action='store_true', help='Send commands to the physical follower')
    parser.add_argument('--server', help='NormaCore Station address (hardware only)')
    parser.add_argument('--follower-bus', help='Explicit follower bus serial (hardware only)')
    parser.add_argument('--repo', type=Path, default=HACKTHON / 'embodied-north-star-hackathon')
    parser.add_argument('--start-tolerance', type=int, default=20, help='Initial tolerance in encoder steps')
    args = parser.parse_args()
    if args.hardware and (not args.server or not args.follower_bus or args.follower_bus == 'auto'):
        parser.error('--hardware requires --server and an explicit --follower-bus serial')
    if args.start_tolerance < 0:
        parser.error('--start-tolerance must be nonnegative')

    trace = None
    try:
        rows, fps, task = read_episode(args.dataset, args.episode)
        reference = [encoder_steps(row['observation.state']) for row in rows]
        goals = [encoder_steps(row['action']) for row in rows]
        mode = 'hardware' if args.hardware else 'ideal offline'
        print(f'Episode {args.episode} | prompt {task} | {len(rows)} frames at {fps} Hz | {mode}', flush=True)
        print(f'Start pose (M1–M8, encoder steps): {reference[0]}', flush=True)
        if args.csv:
            trace = args.csv.open('x', newline='')
            writer = csv.writer(trace)
            writer.writerow(['frame', 'elapsed_s', *(
                f'{name}_m{i}' for name in ('reference', 'goal', 'actual', 'abs_error') for i in MOTOR_IDS)])
        errors = []

        def log(frame, elapsed, expected, target, actual):
            per_joint = [step_distance(a, b) for a, b in zip(expected, actual)]
            errors.extend(per_joint)
            if trace:
                writer.writerow([frame, f'{elapsed:.6f}', *expected, *target, *actual, *per_joint])
                trace.flush()

        if args.hardware:
            if not (args.repo / 'src/teleop/main.py').is_file():
                raise ValueError(f'ElRobot teleop sources not found under {args.repo}')
            asyncio.run(station_replay(args, reference, goals, fps, log))
        else:
            ideal_replay(reference, goals, fps, log)
        print(f'Mean absolute tracking error: {sum(errors) / len(errors):.1f} encoder steps; '
              f'peak: {max(errors)} steps')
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
