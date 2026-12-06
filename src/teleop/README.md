# ST3215 Remote Teleop (ElRobot fork)

Mirror motor positions from a leader ST3215 bus onto a follower bus across two stations.
Adapted from norma-core's `st3215-remote-teleop-py`; [CHANGES.md](CHANGES.md) lists what we changed and why.

Differences from the upstream example:
- **Arm joints (M1–M7)** follow the leader's raw encoder angle plus a per-joint offset, clamped to the follower's
  calibrated arc. Upstream maps "% of the leader's arc → same % of the follower's arc", which drifts by up to 30°
  on our pair because the arcs differ (M5: 279° vs 339°, M7: 356° vs 272°).
- **Gripper (M8)** is binary by default: leader opened more than 20 % of its usable range → follower fully open
  (2822), otherwise fully closed (1230). `--gripper-proportional` gives the upstream proportional behaviour.
- A motor is only skipped when its goal register also matches, so stale goals don't end up in recordings.

## Run

norma-core is imported from `$NORMA_CORE` (default `~/norma-core`). From the repository root:

```bash
uv run --project ~/norma-core/software/station/examples/st3215-remote-teleop-py \
  python src/teleop/main.py \
  --leader-server localhost --leader-bus 5B61034821 \
  --follower-server localhost --follower-bus 5B61034577
```

Offsets are read from `configs/teleop_offsets.json` automatically.

## Flags

| Flag | Default | Notes |
|---|---|---|
| `--leader-server` | required | Station address for the leader bus. |
| `--leader-bus` | `auto` | Bus serial, or `auto` for a single-bus station. |
| `--follower-server` | required | Station address for the follower bus. |
| `--follower-bus` | `auto` | Bus serial, or `auto`. |
| `--mapping angle\|percent` | `angle` | `angle`: M1–M7 follow the leader's raw angle + offset. `percent`: upstream behaviour. |
| `--offsets FILE` | `configs/teleop_offsets.json` | Per-joint follower − leader offsets in encoder steps. Missing file = all zero. |
| `--capture-offsets leader\|follower\|both` | — | Capture offsets instead of running teleop (see below). |
| `--gripper-leader-range CLOSED OPEN` | `1106 2352` | Leader gripper raw positions used as 0 % / 100 %. |
| `--gripper-proportional` | off | Follower gripper follows the leader proportionally instead of open/closed. |

## Capture offsets

Teleop stopped, follower torque off, and both buses given by serial (not `auto`). The offsets for M1–M7 are written
to `--offsets` (default `configs/teleop_offsets.json`).

Both arms already in the same pose, in one step:

```bash
... python src/teleop/main.py <bus flags> --capture-offsets both
```

Or in two steps, which is easier by hand:
1. Pose the leader, then run with `--capture-offsets leader`. The leader pose is saved to
   `configs/teleop_offsets.leader_pose.json`.
2. Pose the follower to match the leader, then run with `--capture-offsets follower`. This writes the offsets.

The offsets depend on the follower's calibration. The committed `configs/teleop_offsets.json` was captured on
2026-12-03 under the calibration in `configs/follower_calibration_2026-12-03.json`, the one the datasets were
recorded with. If the follower is recalibrated, restore that calibration with `scripts/calibration_sync.py restore`,
or capture the offsets again.

## What you'll see

Once a second the loop logs per-bus health:

```
leader@localhost:        freq=20.0 Hz age avg=12.4ms min=4.2ms max=27.0ms
follower@ab-rpi5.server: freq=20.0  Hz age avg=58.1ms min=43.0ms max=98.0ms
```

- **freq**: inference frames received in the last second.
- **age**: time between frame arrival and when the loop sampled it
  (only counted when the frame index advanced).

A bus that pauses prints `(no new frames)`.

## Stop

Ctrl+C. The follower torque is disabled on exit so the arm goes limp, so hold the arm first.
`scripts/torque_hold.py` turns torque back on at the current pose without a jump.
